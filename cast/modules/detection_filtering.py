"""
Detection Filtering Module

This module provides filtering capabilities to remove spurious detections
and improve the quality of object detection results.
"""
import os
import numpy as np
import cv2
import json
import re
import traceback
from typing import List, Dict, Any, Optional, Tuple, Set
from pathlib import Path

# Use the CAST-side Qwen client that talks to local_cli.py (method 2)
from ..utils.api_clients import QwenVLClient
from ..core.common import DetectedObject, OCCLUSION_LEVELS
from ..utils.image_utils import (
    save_image,
    image_to_base64,
    crop_image_with_bbox,
    apply_mask,
)
from ..config.settings import config


class DetectionFilteringModule:
    """Module for filtering object detections"""
    
    def __init__(self):
        self.qwen_client = QwenVLClient()
        self.MAX_QWEN_CROP_SIDE = 512 
        self.MAX_QWEN_CROP_AREA_RATIO = 0.5
        self.MAX_QWEN_IMAGE_SIDE = 1024
    
    def filter_objects_by_occlusion(
        self,
        detected_objects: List[DetectedObject],
        discard_threshold: str = "severe_occlusion",
    ) -> Tuple[List[DetectedObject], List[DetectedObject]]:
        """
        Filter objects based on occlusion levels for generation and discard decisions
        
        Args:
            detected_objects: List of detected objects with occlusion levels
            discard_threshold: Minimum occlusion level to discard objects
            
        Returns:
            objects to process
        """
        # Define occlusion level hierarchy (must stay consistent with OCCLUSION_LEVELS)
        discard_level = OCCLUSION_LEVELS.get(discard_threshold, 2)
        
        objects_to_process = []
        
        for obj in detected_objects:
            obj_level = OCCLUSION_LEVELS.get(getattr(obj, "occlusion_level", "no_occlusion"), 0)
            
            # Discard heavily occluded objects
            if obj_level >= discard_level:
                print(
                    f"Discarding object {obj.id} ({obj.description}) due to "
                    f"{getattr(obj, 'occlusion_level', 'no_occlusion')}"
                )
                continue
                
            objects_to_process.append(obj)
        
        return objects_to_process
    
    def create_annotated_image(
        self,
        image: np.ndarray,
        detected_objects: List[DetectedObject],
    ) -> np.ndarray:
        """
        Create annotated image with numbered bounding boxes for Qwen-VL analysis
        
        Args:
            image: Original RGB image
            detected_objects: List of detected objects
            
        Returns:
            Annotated image with numbered bounding boxes
        """
        annotated = image.copy()
        
        # Generate N distinct colors for bounding boxes
        def generate_distinct_colors(n):
            """Generate N visually distinct colors in BGR format"""
            colors = []
            if n == 0:
                return colors
            
            # Use HSV color space to generate distinct hues
            import colorsys
            for i in range(n):
                hue = i / n
                saturation = 0.9
                value = 0.9
                rgb = colorsys.hsv_to_rgb(hue, saturation, value)
                # Convert to BGR for OpenCV (and scale to 0-255)
                bgr = (int(rgb[2] * 255), int(rgb[1] * 255), int(rgb[0] * 255))
                colors.append(bgr)
            return colors
        
        bbox_colors = generate_distinct_colors(len(detected_objects))
        
        for i, obj in enumerate(detected_objects):
            bbox_color = bbox_colors[i] if i < len(bbox_colors) else (0, 255, 0)
            x1, y1, x2, y2 = int(obj.bbox.x1), int(obj.bbox.y1), int(obj.bbox.x2), int(obj.bbox.y2)
            
            # Draw bounding box
            cv2.rectangle(annotated, (x1, y1), (x2, y2), bbox_color, 3)
            
            # Draw object ID and description
            label = f"{obj.id}: {obj.description}"
            label_size = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2
            )[0]
            label_y = max(y1 - 10, label_size[1] + 10)
            cv2.rectangle(
                annotated,
                (x1, label_y - label_size[1] - 10),
                (x1 + label_size[0] + 10, label_y + 5),
                bbox_color,
                -1,
            )
            cv2.putText(
                annotated,
                label,
                (x1 + 5, label_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 0),
                2,
                cv2.LINE_AA,
            )
        
        return annotated
    
    def filter_by_size(
        self,
        detected_objects: List[DetectedObject],
        image_shape: Tuple[int, int],
        min_area_ratio: float = 0.001,
        max_area_ratio: float = 0.8,
    ) -> List[DetectedObject]:
        """
        Filter objects by their bounding box size relative to the image
        
        Args:
            detected_objects: List of detected objects
            image_shape: Shape of the image (height, width)
            min_area_ratio: Minimum area ratio relative to image size
            max_area_ratio: Maximum area ratio relative to image size
            
        Returns:
            Filtered list of detected objects
        """
        h, w = image_shape[:2]
        image_area = h * w
        
        filtered_objects = []
        
        for obj in detected_objects:
            bbox_area = obj.bbox.width * obj.bbox.height
            area_ratio = bbox_area / image_area
            
            if min_area_ratio <= area_ratio <= max_area_ratio:
                filtered_objects.append(obj)
            else:
                print(
                    f"Filtered out object {obj.id} ({obj.description}): "
                    f"area ratio {area_ratio:.4f} outside range "
                    f"[{min_area_ratio}, {max_area_ratio}]"
                )
        
        print(f"Size filtering: {len(detected_objects)} -> {len(filtered_objects)} objects")
        return filtered_objects

    # -----------------------
    # Qwen response utilities
    # -----------------------
    def _extract_json_from_response(self, response: str) -> Optional[Dict[str, Any]]:
        """
        Robustly extract a JSON object from a possibly messy LLM response.
        
        Handles:
        - Markdown code fences ```json ... ```
        - Extra commentary before/after the JSON
        - Stray text around the JSON block
        """
        if not response:
            return None

        text = response.strip()
        candidates: List[str] = []

        # 1) Look for fenced code blocks
        try:
            fenced_blocks = re.findall(
                r"```(?:json)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE
            )
            for block in fenced_blocks:
                block = block.strip()
                if block:
                    candidates.append(block)
        except re.error:
            pass

        # 2) Whole response as a candidate
        candidates.append(text)

        # 3) Substring between first '{' and last '}'
        first_brace = text.find("{")
        last_brace = text.rfind("}")
        if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
            candidates.append(text[first_brace : last_brace + 1])

        tried = set()
        for cand in candidates:
            cand = cand.strip()
            if not cand or cand in tried:
                continue
            tried.add(cand)
            try:
                return json.loads(cand)
            except json.JSONDecodeError:
                continue

        return None

    def _encode_crop_for_qwen(self, cropped: np.ndarray, bbox_area: float, image_area: float) -> Optional[str]:
        """Resize a crop to a manageable size and encode it for Qwen"""

        if cropped is None or image_area <= 0 or bbox_area <= 0:
            return None

        area_ratio = bbox_area / image_area
        if area_ratio > self.MAX_QWEN_CROP_AREA_RATIO:
            return None

        array = np.array(cropped, copy=False)
        if array.dtype != np.uint8:
            array = np.clip(array, 0, 255).astype(np.uint8)

        h, w = array.shape[:2]
        max_side = self.MAX_QWEN_CROP_SIDE
        if max_side and max(h, w) > max_side:
            scale = max_side / max(h, w)
            new_w = max(1, int(round(w * scale)))
            new_h = max(1, int(round(h * scale)))
            array = cv2.resize(array, (new_w, new_h), interpolation=cv2.INTER_AREA)

        if array.ndim == 2:
            array = cv2.cvtColor(array, cv2.COLOR_GRAY2RGB)
        
        print("Crop size:", array.shape, "bbox_area:", bbox_area, "image_area:", image_area)


        return image_to_base64(array)

    def _get_qwen_scale(self, image: np.ndarray) -> float:
        """Compute the scale used to downsize images for Qwen"""

        if image is None:
            return 1.0

        h, w = image.shape[:2]
        max_side = self.MAX_QWEN_IMAGE_SIDE
        if max_side <= 0 or max(h, w) <= max_side:
            return 1.0

        return max_side / max(h, w)

    def _resize_for_qwen_image(self, image: np.ndarray, scale: float = 1.0) -> np.ndarray:
        """Downsize an image by the provided scale"""

        if image is None:
            raise ValueError("Image must be provided for Qwen filtering")

        if scale <= 0:
            raise ValueError("Scale must be positive")

        if scale >= 1.0:
            return image

        new_w = max(1, int(round(image.shape[1] * scale)))
        new_h = max(1, int(round(image.shape[0] * scale)))
        return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)

    def _build_masked_object(
        self,
        detected_object: DetectedObject,
        original_image: Optional[np.ndarray],
    ) -> Optional[np.ndarray]:
        """Create a masked crop for the object (background removed)"""

        # Start with any existing crop
        crop = detected_object.cropped_image
        if crop is None and original_image is not None:
            crop = crop_image_with_bbox(
                original_image,
                (
                    detected_object.bbox.x1,
                    detected_object.bbox.y1,
                    detected_object.bbox.x2,
                    detected_object.bbox.y2,
                ),
            )

        if crop is None:
            return None

        mask = detected_object.cropped_mask if getattr(detected_object, "cropped_mask", None) is not None else getattr(detected_object, "mask", None)
        if mask is None:
            return crop

        mask_crop = mask
        try:
            if mask_crop.shape[:2] != crop.shape[:2]:
                if (original_image is not None) and mask_crop.shape == original_image.shape[:2]:
                    mask_crop = crop_image_with_bbox(
                        mask_crop,
                        (
                            detected_object.bbox.x1,
                            detected_object.bbox.y1,
                            detected_object.bbox.x2,
                            detected_object.bbox.y2,
                        ),
                    )
                else:
                    mask_crop = cv2.resize(
                        mask_crop,
                        (crop.shape[1], crop.shape[0]),
                        interpolation=cv2.INTER_NEAREST,
                    )
        except Exception:
            mask_crop = cv2.resize(
                mask_crop,
                (crop.shape[1], crop.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )

        return apply_mask(crop, mask_crop)
    
    def filter_by_qwen_vl(
        self,
        image: np.ndarray,
        detected_objects: List[DetectedObject],
        enable_occlusion_filter: bool = True,
        occlusion_threshold: str = "severe_occlusion",
        debug_dir: Optional[Path] = None,
    ) -> List[DetectedObject]:
        """
        Filter detections using Qwen-VL to remove spurious and scene-level detections
        while also assessing occlusion levels for remaining objects.
        
        Args:
            image: Original RGB image
            detected_objects: List of detected objects
            enable_occlusion_filter: Whether to use occlusion-based filtering
            occlusion_threshold: Minimum occlusion level to discard objects
            debug_dir: Optional directory to save Qwen debug artifacts
            
        Returns:
            Filtered list of detected objects with occlusion levels
        """
        if not detected_objects:
            return detected_objects
        
        qwen_model_env = os.environ.get("QWEN_LOCAL_MODEL", "<unset>")
        print(
            f"Filtering detections using Qwen-VL (QWEN_LOCAL_MODEL={qwen_model_env}) on {len(detected_objects)} objects."
        )
        
        # Create annotated image (drawing logic unchanged)
        annotated_image = self.create_annotated_image(image, detected_objects)
        
        # Optional debug directory for Qwen interaction
        qwen_debug_dir: Optional[Path] = None
        if debug_dir is not None:
            qwen_debug_dir = debug_dir / "detection_filtering_debug" / "qwen_filtering"
            qwen_debug_dir.mkdir(parents=True, exist_ok=True)
            # Save the exact annotated image sent to Qwen
            try:
                save_image(annotated_image, qwen_debug_dir / "annotated_for_qwen.png")
            except Exception as e:
                print(f"Warning: Failed to save annotated_for_qwen.png: {e}")
        
        # Determine how much to downscale before talking to Qwen
        qwen_scale = self._get_qwen_scale(image)

        # Prepare detection data for Qwen-VL
        valid_ids = {obj.id for obj in detected_objects}
        object_lookup: Dict[int, DetectedObject] = {obj.id: obj for obj in detected_objects}
        image_area = float(image.shape[0] * image.shape[1]) if image is not None else 0.0
        objects_payload = []
        for obj in detected_objects:
            obj_entry: Dict[str, Any] = {
                "id": obj.id,
                "description": obj.description,
                "confidence": obj.confidence,
                "bbox": {
                    "x1": int(round(obj.bbox.x1 * qwen_scale)),
                    "y1": int(round(obj.bbox.y1 * qwen_scale)),
                    "x2": int(round(obj.bbox.x2 * qwen_scale)),
                    "y2": int(round(obj.bbox.y2 * qwen_scale)),
                },
            }
            # Add cropped image base64 when available (for stricter, crop-aware reasoning)
            cropped = getattr(obj, "cropped_image", None)
            if cropped is not None:
                try:
                    bbox_area = max(0.0, obj.bbox.width * obj.bbox.height)
                    crop_b64 = self._encode_crop_for_qwen(cropped, bbox_area, image_area)
                    if crop_b64:
                        obj_entry["crop_image_base64"] = crop_b64
                except Exception as e:
                    print(f"Warning: Failed to encode crop for object {obj.id}: {e}")
            objects_payload.append(obj_entry)
        
        detection_data: Dict[str, Any] = {"objects": objects_payload}
        
        # Save detection_data for debugging
        if qwen_debug_dir is not None:
            try:
                with open(qwen_debug_dir / "qwen_detection_input.json", "w", encoding="utf-8") as f:
                    json.dump(detection_data, f, indent=2)
            except Exception as e:
                print(f"Warning: Failed to save qwen_detection_input.json: {e}")
        
        # Call Qwen-VL for filtering via the CAST-side client (local_cli.py underneath)
        try:
            raw_responses: List[str] = []
            aggregated_keep: List[Any] = []
            aggregated_remove: List[Any] = []
            aggregated_reasoning: List[str] = []

            def _default_caption(obj: Optional[DetectedObject], obj_id: Any) -> str:
                base = None
                if obj is not None:
                    base = getattr(obj, "vlm_caption", None) or getattr(obj, "description", None)
                if not base:
                    base = f"object_{obj_id}"
                return str(base)

            def _normalize_keep_item(keep_item: Any) -> Optional[Dict[str, Any]]:
                if isinstance(keep_item, int):
                    obj = object_lookup.get(keep_item)
                    return {
                        "id": keep_item,
                        "occlusion_level": "no_occlusion",
                        "caption": _default_caption(obj, keep_item),
                    }
                if isinstance(keep_item, dict):
                    obj_id = keep_item.get("id")
                    if obj_id is None:
                        return None
                    if obj_id not in valid_ids:
                        return None
                    occlusion_level = keep_item.get("occlusion_level", "no_occlusion")
                    if occlusion_level not in OCCLUSION_LEVELS:
                        occlusion_level = "no_occlusion"
                    keep_item["occlusion_level"] = occlusion_level
                    caption = keep_item.get("caption")
                    if not caption:
                        caption = _default_caption(object_lookup.get(obj_id), obj_id)
                        keep_item["caption"] = caption
                    return keep_item
                return None

            def _append_keep_default(obj_id: int, level: str = "no_occlusion") -> None:
                normalized_level = level if level in OCCLUSION_LEVELS else "no_occlusion"
                aggregated_keep.append(
                    {
                        "id": obj_id,
                        "occlusion_level": normalized_level,
                        "caption": _default_caption(object_lookup.get(obj_id), obj_id),
                    }
                )

            for obj in detected_objects:
                masked_input = self._build_masked_object(obj, image)
                if masked_input is None:
                    print(
                        f"Warning: Could not build masked image for object {obj.id}; keeping it"
                    )
                    _append_keep_default(obj.id)
                    continue

                obj_entry: Dict[str, Any] = {
                    "id": obj.id,
                    "description": obj.description,
                    "confidence": obj.confidence,
                    "bbox": {
                        "x1": int(round(obj.bbox.x1 * qwen_scale)),
                        "y1": int(round(obj.bbox.y1 * qwen_scale)),
                        "x2": int(round(obj.bbox.x2 * qwen_scale)),
                        "y2": int(round(obj.bbox.y2 * qwen_scale)),
                    },
                }

                single_detection: Dict[str, Any] = {"objects": [obj_entry]}
                if qwen_debug_dir is not None:
                    try:
                        with open(
                            qwen_debug_dir / f"qwen_detection_input_obj_{obj.id}.json",
                            "w",
                            encoding="utf-8",
                        ) as f:
                            json.dump(single_detection, f, indent=2)
                    except Exception as e:
                        print(
                            f"Warning: Failed to save qwen_detection_input_obj_{obj.id}.json: {e}"
                        )
                    try:
                        save_image(masked_input, qwen_debug_dir / f"qwen_masked_obj_{obj.id}.png")
                    except Exception as e:
                        print(f"Warning: Failed to save qwen_masked_obj_{obj.id}.png: {e}")

                print(f"[DetectionFilteringModule] Calling Qwen-VL filter_detections for object {obj.id}...")
                filter_response = self.qwen_client.filter_detections(
                    masked_input, single_detection, annotated_image
                )

                # save masked_input and single_detection for debugging
                if qwen_debug_dir is not None:
                    try:
                        save_image(masked_input, qwen_debug_dir / f"qwen_masked_obj_{obj.id}.png")
                        save_image(single_detection, qwen_debug_dir / f"qwen_masked_obj_{obj.id}.png")
                    except Exception as e:
                        print(f"Warning: Failed to save qwen_masked_obj_{obj.id}.png: {e}")

                if not filter_response:
                    print(
                        f"Warning: No response for object {obj.id}; treating it as kept"
                    )
                    _append_keep_default(obj.id)
                    continue

                if qwen_debug_dir is not None:
                    try:
                        with open(
                            qwen_debug_dir / f"qwen_raw_response_obj_{obj.id}.txt",
                            "w",
                            encoding="utf-8",
                        ) as f:
                            f.write(filter_response)
                    except Exception as e:
                        print(f"Warning: Failed to save qwen_raw_response_obj_{obj.id}.txt: {e}")

                raw_responses.append(
                    f"--- object {obj.id} ---\n{filter_response.strip()}\n"
                )

                result = self._extract_json_from_response(filter_response)
                if result is None:
                    print(
                        f"Warning: Failed to parse Qwen-VL response for object {obj.id}; keeping it"
                    )
                    _append_keep_default(obj.id)
                    continue

                aggregated_reasoning.append(result.get("reasoning", ""))
                normalized_keep: List[Dict[str, Any]] = []
                for keep_item in result.get("keep", []):
                    normalized = _normalize_keep_item(keep_item)
                    if normalized is not None:
                        normalized_keep.append(normalized)
                aggregated_keep.extend(normalized_keep)
                aggregated_remove.extend(result.get("remove", []))

            if qwen_debug_dir is not None:
                try:
                    with open(
                        qwen_debug_dir / "qwen_raw_response.txt", "w", encoding="utf-8"
                    ) as f:
                        f.write('\n'.join(raw_responses))
                except Exception as e:
                    print(f"Warning: Failed to save qwen_raw_response.txt: {e}")

            reasoning = " | ".join([r for r in aggregated_reasoning if r])
            if qwen_debug_dir is not None:
                try:
                    with open(
                        qwen_debug_dir / "qwen_parsed_response.json",
                        "w",
                        encoding="utf-8",
                    ) as f:
                        json.dump(
                            {
                                "keep": aggregated_keep,
                                "remove": aggregated_remove,
                                "reasoning": reasoning,
                            },
                            f,
                            indent=2,
                        )
                except Exception as e:
                    print(f"Warning: Failed to save qwen_parsed_response.json: {e}")

            print(f"Qwen-VL filtering reasoning: {reasoning}")

            keep_objects = aggregated_keep
            remove_info = aggregated_remove

            # Create mapping from object ID to occlusion level and caption
            occlusion_map: Dict[int, str] = {}
            caption_map: Dict[int, str] = {}
            remove_ids: Set[int] = set()
            remove_reason_map: Dict[int, str] = {}

            if isinstance(keep_objects, list):
                for keep_item in keep_objects:
                    if isinstance(keep_item, dict):
                        obj_id = keep_item.get("id")
                        if obj_id is None or obj_id not in valid_ids:
                            continue
                        occlusion_level = keep_item.get("occlusion_level", "no_occlusion")
                        caption = keep_item.get("caption") or _default_caption(object_lookup.get(obj_id), obj_id)
                        if occlusion_level not in OCCLUSION_LEVELS:
                            occlusion_level = "no_occlusion"
                        occlusion_map[obj_id] = occlusion_level
                        caption_map[obj_id] = caption
                    elif isinstance(keep_item, int):
                        if keep_item in valid_ids:
                            occlusion_map[keep_item] = "no_occlusion"
                            caption_map[keep_item] = _default_caption(object_lookup.get(keep_item), keep_item)

            if isinstance(remove_info, list):
                for remove_item in remove_info:
                    if isinstance(remove_item, dict):
                        rid = remove_item.get("id")
                        if rid is not None and rid in valid_ids:
                            remove_ids.add(rid)
                            remove_reason_map[rid] = remove_item.get("reason", "Not specified")
                    elif (
                        isinstance(remove_item, list)
                        and len(remove_item) >= 2
                        and isinstance(remove_item[0], int)
                    ):
                        rid = remove_item[0]
                        if rid in valid_ids:
                            remove_ids.add(rid)
                            remove_reason_map[rid] = remove_item[1]

            keep_ids = set(occlusion_map.keys()) & valid_ids

            
            # Filter objects based on Qwen-VL response and occlusion threshold
            filtered_objects: List[DetectedObject] = []
            threshold_level = OCCLUSION_LEVELS.get(occlusion_threshold, 2)
            
            for obj in detected_objects:
                if obj.id in remove_ids:
                    reason = remove_reason_map.get(obj.id, "Not specified")
                    print(
                        f"Removed object {obj.id} ({obj.description}) "
                        f"by Qwen-VL: {reason}"
                    )
                    continue

                if obj.id in keep_ids:
                    # Add occlusion level and VLM caption to the object
                    obj.occlusion_level = occlusion_map.get(obj.id, "no_occlusion")
                    obj.vlm_caption = caption_map.get(obj.id)
                    
                    if enable_occlusion_filter and OCCLUSION_LEVELS.get(
                        obj.occlusion_level, 0
                    ) >= threshold_level:
                        print(
                            f"Discarding object {obj.id} ({obj.description}) "
                            f"due to {obj.occlusion_level}"
                        )
                        continue
                    
                    filtered_objects.append(obj)
                    caption_info = (
                        f" [VLM caption: {obj.vlm_caption}]" if obj.vlm_caption else ""
                    )
                    print(
                        f"Keeping object {obj.id} ({obj.description}) with "
                        f"occlusion level: {obj.occlusion_level}{caption_info}"
                    )
            
            print(
                f"Qwen-VL filtering: {len(detected_objects)} -> "
                f"{len(filtered_objects)} objects"
            )
            return filtered_objects
        
        except json.JSONDecodeError as e:
            print(f"Warning: Failed to parse Qwen-VL response as JSON: {e}")
            print(f"Response was: {filter_response}")
            return detected_objects
        except Exception as e:
            traceback.print_exc()
            print(f"Warning: Error in Qwen-VL filtering: {e}")
            return detected_objects
    
    def run(
        self,
        image: np.ndarray,
        detected_objects: List[DetectedObject],
        use_qwen_filter: bool = True,
        use_size_filter: bool = True,
        use_occlusion_filter: bool = True,
        occlusion_threshold: str = "severe_occlusion",
        min_area_ratio: float = 0.001,
        max_area_ratio: float = 0.8,
        output_dir: Optional[Path] = None,
    ) -> List[DetectedObject]:
        """
        Run the complete detection filtering pipeline
        
        Args:
            image: Original RGB image
            detected_objects: List of detected objects to filter
            use_qwen_filter: Whether to use Qwen-VL filtering
            use_size_filter: Whether to use size-based filtering
            use_occlusion_filter: Whether to use occlusion-based filtering
            occlusion_threshold: Minimum occlusion level to discard objects
            min_area_ratio: Minimum area ratio for size filtering
            max_area_ratio: Maximum area ratio for size filtering
            output_dir: Optional directory to save filtering results
            
        Returns:
            Filtered list of detected objects
        """
        print("Starting detection filtering pipeline.")
        
        filtered_objects = detected_objects.copy()
        
        # Step 1: Size-based filtering
        if use_size_filter:
            print("\nApplying size-based filtering.")
            filtered_objects = self.filter_by_size(
                filtered_objects, image.shape, min_area_ratio, max_area_ratio
            )
        
        # Step 2: Qwen-VL based filtering (local Qwen via local_cli)
        if use_qwen_filter and len(filtered_objects) > 0:
            print("\nApplying Qwen-VL based filtering.")
            filtered_objects = self.filter_by_qwen_vl(
                image,
                filtered_objects,
                enable_occlusion_filter=use_occlusion_filter,
                occlusion_threshold=occlusion_threshold,
                debug_dir=output_dir,
            )
        
        # Save results if output directory is provided
        if output_dir:
            self._save_filtering_results(
                image, detected_objects, filtered_objects, output_dir
            )
        
        print(
            f"\nFiltering complete: {len(detected_objects)} -> "
            f"{len(filtered_objects)} objects"
        )
        return filtered_objects
    
    def _save_filtering_results(
        self,
        image: np.ndarray,
        original_objects: List[DetectedObject],
        filtered_objects: List[DetectedObject],
        output_dir: Path,
    ) -> None:
        """Save filtering results for analysis"""
        filter_dir = output_dir / "detection_filtering"
        filter_dir.mkdir(exist_ok=True, parents=True)
        
        # Save annotated images
        original_annotated = self.create_annotated_image(image, original_objects)
        filtered_annotated = self.create_annotated_image(image, filtered_objects)
        
        save_image(original_annotated, filter_dir / "original_detections.png")
        save_image(filtered_annotated, filter_dir / "filtered_detections.png")
        
        # Save filtering summary
        filtering_summary = {
            "original_count": len(original_objects),
            "filtered_count": len(filtered_objects),
            "removed_objects": [
                {
                    "id": obj.id,
                    "description": obj.description,
                    "confidence": obj.confidence,
                }
                for obj in original_objects
                if obj.id not in [f_obj.id for f_obj in filtered_objects]
            ],
            "kept_objects": [
                {
                    "id": obj.id,
                    "description": obj.description,
                    "confidence": obj.confidence,
                    "occlusion_level": getattr(obj, "occlusion_level", "no_occlusion"),
                    "vlm_caption": getattr(obj, "vlm_caption", None),
                }
                for obj in filtered_objects
            ],
        }
        
        with open(filter_dir / "filtering_summary.json", "w", encoding="utf-8") as f:
            json.dump(filtering_summary, f, indent=2)
        
        print(f"Filtering results saved to: {filter_dir}")
