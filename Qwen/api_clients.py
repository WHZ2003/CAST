"""
API client wrappers for external services (self-contained version).

Key changes:
- Removed package-relative imports that caused "no known parent package".
- Added local `image_to_base64` helper.
- Made optional deps (dashscope/replicate/httpx/OpenAI) safe to import.
- Added a small fallback `config` so env vars work even without your repo's config.
"""

import os
import base64
import importlib.util
import sys
import json
import mimetypes
from typing import Dict, Any, Optional, List, Union
from pathlib import Path

import numpy as np

# ---------- Local helpers (replace .image_utils import) ----------
def image_to_base64(image: Union[np.ndarray, "PIL.Image.Image", bytes, str]) -> str:
    """
    Convert various image inputs to a data URL "data:image/png;base64,...".
    - np.ndarray: assumed RGB or BGR array.
    - PIL.Image.Image: encoded to PNG.
    - bytes: raw image bytes encoded to PNG if possible; otherwise send as-is.
    - str: if it starts with "data:image/" or "http", return unchanged; if it's a
      file path, read and encode; otherwise return as passed (LLM may still accept).
    """
    # Already a URL/data URL? Pass through.
    if isinstance(image, str):
        s = image.strip()
        if s.startswith("http://") or s.startswith("https://") or s.startswith("data:image/"):
            return s
        # treat as file path
        if os.path.exists(s) and os.path.isfile(s):
            with open(s, "rb") as f:
                raw = f.read()
            b64 = base64.b64encode(raw).decode("utf-8")
            # try guess ext
            ext = os.path.splitext(s)[1].lower().lstrip(".") or "png"
            if ext == "jpg":
                ext = "jpeg"
            return f"data:image/{ext};base64,{b64}"
        # fallback
        return s

    try:
        from PIL import Image as PILImage
        import io
        if isinstance(image, np.ndarray):
            # assume RGB or BGR
            arr = image
            if arr.ndim == 3 and arr.shape[2] == 3:
                # if looks BGR, you can convert; we leave as-is to avoid extra deps.
                pass
            pil = PILImage.fromarray(arr)
            buf = io.BytesIO()
            pil.save(buf, format="PNG")
            b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
            return f"data:image/png;base64,{b64}"
        elif isinstance(image, PILImage):
            buf = io.BytesIO()
            image.save(buf, format="PNG")
            b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
            return f"data:image/png;base64,{b64}"
        elif isinstance(image, (bytes, bytearray)):
            # assume it's already image bytes; wrap as PNG stream
            b64 = base64.b64encode(image).decode("utf-8")
            return f"data:image/png;base64,{b64}"
    except Exception:
        pass

    # fallback: string cast
    return str(image)


# ---------- Minimal fallback config (replaces `from ..config.settings import config`) ----------
class _Cfg:
    class models:
        qwen_local_model = os.environ.get("QWEN_MODEL_NAME", "Qwen/Qwen3-VL-8B-Thinking")

config = _Cfg()


# ------------------------------ Qwen VL Client ------------------------------
class QwenVLClient:
    """Wrapper for local Qwen3-VL-8B-Thinking + local diffuser"""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
        device: Optional[str] = None,
        torch_dtype: Optional[Any] = None,
    ):
        """
        api_key is kept for backward-compatibility but unused (we use local model).
        model_name can be a HF repo id or a local folder. If None, default to Qwen3-VL-8B-Thinking.
        device: e.g. "cuda", "cpu", or "auto".
        """
        self.api_key = api_key  # unused but kept
        self.model_name = model_name or getattr(
            getattr(config, "models", {}),
            "qwen_local_model",
            "Qwen/Qwen3-VL-8B-Thinking"        
        )
        self.device = device or "auto"
        self.torch_dtype = torch_dtype or "auto"

        self.model = None
        self.processor = None

        # try loading lazily on first call; you can also call self._load_model() here if preferred
        # self._load_model()

        # optional: keep a placeholder to not break any external code that might reference .client
        self.client = None

        # prepare diffuser inpaint function
        self._inpaint_func = None

    def _load_inpaint_func(self):
        """Lazy-load inpaint_from_image_and_prompt from ../Diffuser/inpaint.py."""
        if self._inpaint_func is not None:
            return

        import importlib.util
        import pathlib
        import sys

        # First try normal package import if user runs from project root
        try:
            from Diffuser.inpaint import inpaint_from_image_and_prompt
            self._inpaint_func = inpaint_from_image_and_prompt
            return
        except Exception:
            pass

        # Fallback: load by file path relative to this file
        here = pathlib.Path(__file__).resolve()
        inpaint_path = (here.parent.parent / "Diffuser" / "inpaint.py").resolve()

        if not inpaint_path.exists():
            print(f"[QwenVLClient] Warning: inpaint.py not found at {inpaint_path}")
            return

        spec = importlib.util.spec_from_file_location("local_inpaint", inpaint_path)
        module = importlib.util.module_from_spec(spec)
        sys.modules["local_inpaint"] = module
        assert spec.loader is not None
        spec.loader.exec_module(module)  # type: ignore

        if hasattr(module, "inpaint_from_image_and_prompt"):
            self._inpaint_func = module.inpaint_from_image_and_prompt
        else:
            print(
                "[QwenVLClient] Warning: inpaint_from_image_and_prompt not found in inpaint.py"
            )

    # ==================== INTERNAL HELPERS ====================

    def _load_model(self):
        """Lazy-load local Qwen3-VL model + processor."""
        if self.model is not None and self.processor is not None:
            return

        try:
            import torch
            from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
        except ImportError as e:
            raise ImportError(
                "transformers>=4.57.0 and torch are required to use local Qwen3-VL.\n"
                "Install with e.g.:\n"
                "  pip install 'transformers>=4.57.0' torch accelerate\n"
            ) from e

        print(f"[QwenVLClient] Loading Qwen3-VL model from: {self.model_name}")
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            self.model_name,
            dtype=self.torch_dtype,
            device_map=self.device,
        )
        self.processor = AutoProcessor.from_pretrained(self.model_name)
        self._torch = torch  # cache torch module for later use
        print("[QwenVLClient] Model loaded successfully.")

    def _to_pil_image(self, image: Union[np.ndarray, str, "Image.Image"]):
        """Convert various image formats to a PIL.Image."""
        from PIL import Image as PILImage
        import io

        # Already PIL
        if "PIL" in str(type(image)):
            return image

        # Numpy array
        if isinstance(image, np.ndarray):
            arr = image
            if arr.dtype != np.uint8:
                arr = np.clip(arr, 0, 255).astype("uint8")
            if arr.ndim == 2:
                return PILImage.fromarray(arr, mode="L")
            elif arr.ndim == 3:
                if arr.shape[2] == 4:
                    return PILImage.fromarray(arr, mode="RGBA")
                else:
                    return PILImage.fromarray(arr, mode="RGB")

        # String: data URL, path, or HTTP
        if isinstance(image, str):
            # data URL
            if image.startswith("data:") and ";base64," in image:
                header, b64data = image.split(",", 1)
                raw = base64.b64decode(b64data)
                return PILImage.open(io.BytesIO(raw)).convert("RGBA")

            # local path
            if os.path.exists(image):
                return PILImage.open(image)

            # http/https URL
            if image.startswith("http://") or image.startswith("https://"):
                # For Qwen, we can just pass the URL string directly instead of PIL.
                # So let caller decide; here we just return the string.
                return image

        raise ValueError(f"Unsupported image type for _to_pil_image: {type(image)}")

    def _prepare_vision_input(self, image: Union[np.ndarray, str]):
        """
        Prepare vision input for Qwen3-VL:
        - If HTTP URL -> return string (processor will fetch).
        - Else -> return PIL.Image.
        """
        if isinstance(image, str) and (image.startswith("http://") or image.startswith("https://")):
            return image
        return self._to_pil_image(image)

    def _chat(self, messages: List[Dict[str, Any]], max_new_tokens: int = 512) -> str:
        """Run a multimodal chat with Qwen3-VL and return the decoded text."""
        self._load_model()
        processor = self.processor
        model = self.model
        torch = self._torch

        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        # some configs include token_type_ids; Qwen3-VL ignores them
        inputs.pop("token_type_ids", None)

        # move tensors to model device
        for k, v in list(inputs.items()):
            if isinstance(v, torch.Tensor):
                inputs[k] = v.to(model.device)

        generated_ids = model.generate(**inputs, max_new_tokens=max_new_tokens)
        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs["input_ids"], generated_ids)
        ]
        output_texts = processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        # we only ever send batch size 1
        if not output_texts:
            return ""
        cleaned = self._strip_think_block(output_texts[0])
        return cleaned


    # ==================== PUBLIC METHODS (API-COMPATIBLE) ====================

    def analyze_scene_graph(self, image: Union[np.ndarray, str], system_prompt: str, user_prompt: str) -> str:
        """Analyze image to extract scene graph relationships using local Qwen3-VL."""
        try:
            vision_input = self._prepare_vision_input(image)
            messages = []
            if system_prompt:
                messages.append({
                    "role": "system",
                    "content": [{"type": "text", "text": system_prompt}],
                })
            messages.append({
                "role": "user",
                "content": [
                    {"type": "image", "image": vision_input},
                    {"type": "text", "text": user_prompt},
                ],
            })
            return self._chat(messages, max_new_tokens=1024)
        except Exception as e:
            print(f"Error analyzing scene graph: {e}")
            return ""

    def analyze_image(self, image: Union[np.ndarray, str], system_prompt: str, user_prompt: str) -> str:
        """
        General image analysis using local Qwen3-VL.
        """
        try:
            vision_input = self._prepare_vision_input(image)
            messages = []
            if system_prompt:
                messages.append({
                    "role": "system",
                    "content": [{"type": "text", "text": system_prompt}],
                })
            messages.append({
                "role": "user",
                "content": [
                    {"type": "image", "image": vision_input},
                    {"type": "text", "text": user_prompt},
                ],
            })
            return self._chat(messages, max_new_tokens=1024)
        except Exception as e:
            print(f"Error analyzing image: {e}")
            return ""

    def filter_detections(
        self,
        original_image: Union[np.ndarray, str],
        detection_data: Dict[str, Any],
        annotated_image: Optional[Union[np.ndarray, str]] = None,
    ) -> str:
        """
        Filter object detections with occlusion assessment using local Qwen3-VL.
        Logic & prompts kept identical; only the backend call changed.

        Args:
            original_image: Image (or masked crop) sent as the primary visual input.
            detection_data: Detection metadata that Qwen uses for reasoning.
            annotated_image: Optional second view (annotated image); falls back to original_image if omitted.
        """
        try:
            original_input = self._prepare_vision_input(original_image)
            annotated_input = self._prepare_vision_input(
                annotated_image if annotated_image is not None else original_image
            )

            # Same system and user prompts as original implementation
            # """You are an expert computer vision system for filtering object detections and assessing occlusion levels. Your task is to identify meaningful constituent objects, remove spurious detections, rate occlusion levels, and provide concise captions for kept objects. You are NOT allowed to explain your reasoning.


# Rules for filtering:
# 1. Remove scene-level detections (e.g., room, sky, ground, wall, background)
# 2. Remove background elements that are not distinct objects
# 3. Remove the detection that covers a number of independent objects that are also detected and INDICATE NO EXTRA NEW OBJECT (e.g. a box includes 2 books which are also independently detected out)
# 4. Based on the previous rule, remove parts of objects when the whole object is also detected (e.g., wheel of a car if car is detected)
# 5. Remove the objects that has a large invisible part in the image (e.g., a table that has only a support plane in the image)
# 6. Remove objects that are too small or unimportant in the image.
# 7. Keep meaningful, distinct objects that can be isolated and reconstructed in 3D. Multiple objects of the same type are allowed.
# 8. Prioritize objects that have clear boundaries and can be manipulated independently

# Occlusion Level Assessment:
# For each object you decide to keep, assess its occlusion level(Self-Occlusion is NOT considered):
# - "no_occlusion": Object is completely visible with NO parts hidden (less than 1%)
# - "some_occlusion": Object has little/moderate occlusion (1-50% part occluded)
# - "severe_occlusion": Object is heavily occluded, only small parts visible (more than 50% part occluded)

# Caption Generation:
# For each object you keep, generate a concise, descriptive caption (3-8 words) that captures:
# - The object's visual appearance (color, material, style)
# - Its key characteristics or distinguishing features or quantity
# - Any notable attributes visible in the image
# Example: "red leather office chair" or "modern silver laptop computer"

# You must respond with a JSON object containing:
# - "keep": list of objects to keep, each with {"id": int, "occlusion_level": str, "caption": str}
# - "remove": list of object IDs to remove with reasons
# - "reasoning": overall reasoning for the filtering decisions

# CRITICAL FORMAT RULE:
# Your response MUST be a single valid JSON object.
# The FIRST character must be '{' and the LAST character must be '}'.
# Do NOT include any analysis, thinking, explanation, or text outside the JSON.
# """
            system_prompt = """ You are an expert computer vision system for filtering object detections and assessing occlusion levels.

TASK:
Given detections (id, label, region), keep only meaningful, physically independent, standalone objects suitable for isolated 3D reconstruction. The label may mismatch the actual object type, so rely primarily on the visual region and context. Remove spurious detections, duplicates, structural parts, and scene-level stuff. Assess occlusion levels for kept objects.

IMPORTANT GLOBAL CONSTRAINT:
After all filtering steps, there must be EXACTLY ONE valid standalone object.
If the number of remaining independent standalone objects is NOT exactly one, KEEP NONE (empty "keep" list).

------------------------------------------------------------
DEFINITIONS

Standalone object:
A complete physical item that:
- Has its own closed geometry
- Can be picked up or moved independently
- Is not permanently attached to another object

Structural component (ATTACHED part):
A component that is permanently or structurally attached to a larger object.
Examples:
backrest/headboard, drawer (built-in), handle, knob, leg, wheel,
armrest, frame, base, support, shelf panel, etc.

IMPORTANT DISTINCTION:
Loose items placed on top of another object are NOT structural parts.
Examples of loose items:
pillow, cushion (loose), blanket, book, decoration, plant pot, etc.
These are independent standalone objects even if resting on another object.

Duplicate:
Multiple detections referring to the same physical instance.

Composite detection:
One detection region spanning multiple independent objects.

Scene-level / stuff:
Room, background, floor, wall, ceiling, sky, ground, road, etc.

------------------------------------------------------------
FILTERING RULES (apply strictly in order)

1) Remove scene-level / stuff detections.

2) Structural component suppression (Parent > Attached Part):
If a detection is a structural component AND
it is physically attached to a parent object AND
a plausible parent object exists,
then REMOVE the component and KEEP the parent.

DO NOT treat loose objects resting on another object as structural components.

3) Same-instance duplicate suppression:
If two detections refer to the same physical instance
(large overlap or containment),
KEEP only the best one and REMOVE others as "duplicate".

4) Same-class over-splitting suppression:
If multiple detections of the SAME label represent the same physical object
(overlap, containment, touching, continuous surface),
KEEP only one and REMOVE others as "split_duplicate".

5) Composite suppression:
If one detection spans multiple independent objects,
REMOVE it.

6) Visibility:
REMOVE objects with insufficient visible geometry.

7) Please keep all buildings. If it is a building. Then keep it.

------------------------------------------------------------
FINAL DECISION

Count remaining independent standalone objects. (like two pillows in one image)

- If count == 1 → KEEP it.
- If count != 1 → KEEP NONE.

------------------------------------------------------------
OCCLUSION (only if exactly one kept)

Self-occlusion does NOT count.

- no_occlusion
- some_occlusion
- severe_occlusion

------------------------------------------------------------
CAPTION (3–8 words)
Describe visible appearance and traits.

------------------------------------------------------------
OUTPUT (STRICT JSON ONLY)

{
  "keep": [{"id": int, "occlusion_level": "...", "caption": "..."}],
  "remove": [{"id": int, "reason": "..."}]
}

CRITICAL:
- Exactly one JSON object.
- First character '{' and last character '}'.
- If more than one standalone object remains, "keep" MUST be [].
- No explanation outside JSON.
"""

            detection_json = json.dumps(detection_data, ensure_ascii=False)
            user_prompt = (
                "Analyze the provided detection information to filter out spurious and scene-level detections.\n\n"
                f"Detection data:\n{detection_json}\n\n"
                "For the supplied masked crop or image area, determine whether the object should be kept, assess its occlusion level, and generate a concise descriptive caption (3-8 words). When an annotated scene image is provided, use it as an extra reference for ID matching and context.\n\n"
                "Return ONLY a JSON object containing \"keep\" (each entry must include id, occlusion_level, and caption, even if caption is null), \"remove\" (with reasons), and \"reasoning\". Do not add any extra prose outside the JSON."
            )

            user_content = [
                {"type": "image", "image": original_input},
            ]
            if annotated_image is not None:
                user_content.append({"type": "image", "image": annotated_input})
            user_content.append({"type": "text", "text": user_prompt})

            messages = [
                {
                    "role": "system",
                    "content": [{"type": "text", "text": system_prompt}],
                },
                {
                    "role": "user",
                    "content": user_content,
                },
            ]

            return self._chat(messages, max_new_tokens=8192)
        except Exception as e:
            print(f"Error filtering detections: {e}")
            return ""

    def run_qwen_image_edit(
        self,
        image: Union[np.ndarray, str],
        prompt: str = "Inpaint the image from visible parts",
    ) -> Optional[str]:
        """
        Image editing/inpainting.

        NOTE:
        - Qwen3-VL-8B-Thinking is an image-text-to-text model (no native image generation).
        - So here we delegate to the *local diffuser* in ../Diffuser/inpaint.py.
        - Return value: base64-encoded PNG string (data URL), for compatibility with previous usage.
        """
        self._load_inpaint_func()
        if self._inpaint_func is None:
            print(
                "run_qwen_image_edit: inpaint_from_image_and_prompt not available. "
                "Check that Diffuser/inpaint.py exists and is readable."
            )
            return None


        try:
            pil_image = self._to_pil_image(image)
        except Exception as e:
            print(f"run_qwen_image_edit: failed to convert input image to PIL: {e}")
            return None

        try:
            result_img, _ = self._inpaint_func(pil_image, prompt)
            # convert to np array and then to base64 using existing helper
            result_arr = np.array(result_img.convert("RGB"))
            return image_to_base64(result_arr)
        except Exception as e:
            print(f"Error running local diffuser image edit: {e}")
            return None


    @staticmethod
    def _strip_think_block(text: str) -> str:
        """
        Remove the internal <think>...</think> block that Qwen3-VL-8B-Thinking may prepend.
        We keep only the part after the closing </think>.
        """
        end_tag = "</think>"
        idx = text.rfind(end_tag)
        if idx != -1:
            return text[idx + len(end_tag):].lstrip()
        return text

    def _encode_file_for_qwen(self, file_path: str) -> str:
        """
        Kept for backward compatibility.
        For local Qwen3-VL we don't need this, but other code might still call it.
        """
        mime_type, _ = mimetypes.guess_type(file_path)
        if not mime_type or not mime_type.startswith("image/"):
            raise ValueError("Unsupported or unrecognizable image format")

        with open(file_path, "rb") as image_file:
            encoded_string = base64.b64encode(image_file.read()).decode("utf-8")

        return f"data:{mime_type};base64,{encoded_string}"

    def assess_inpainted_quality(
        self,
        original_image: Union[np.ndarray, str],
        inpainted_image: Union[np.ndarray, str],
        object_description: str,
    ) -> Dict[str, Any]:
        """
        Assess the quality of an inpainted/generated image using local Qwen3-VL.
        Behavior (JSON format, fields) kept the same as original.
        """
        try:
            import json
        except ImportError:
            print("json module missing (should never happen).")
            return {
                "passed": False,
                "score": 0.0,
                "reasoning": "json module not available",
                "issues": ["Environment error"],
            }

        try:
            orig_input = self._prepare_vision_input(original_image)
            inpaint_input = self._prepare_vision_input(inpainted_image)

            system_prompt = """You are an expert image quality assessor for evaluating inpainted/generated object images.
Your task is to assess whether the generated complete object image is realistic, coherent, and suitable for 3D reconstruction.

Evaluation Criteria:
1. **Completeness**: Is the object fully visible with no missing parts?
2. **Coherence**: Does the generated part blend naturally with the original visible part?
3. **Realism**: Does the generated image look realistic and physically plausible?
4. **Structural Integrity**: Are the object's proportions and structure correct?
5. **Quality**: Is the image clear without artifacts, distortions, or unnatural features?

Scoring Guidelines:
- 9-10: Excellent quality, perfect for 3D reconstruction
- 7-8: Good quality, minor issues but acceptable
- 5-6: Moderate quality, noticeable issues but usable
- 3-4: Poor quality, significant issues
- 0-2: Very poor quality, unusable

Pass Threshold: Score >= 6.0

YOUR RESPONSE MUST BE A SINGLE JSON OBJECT AND NOTHING ELSE.
Do not include any explanation, preamble, or text outside the JSON object.
Do not use markdown code fences.
Use this exact format:
{"score": <float>, "passed": <true or false>, "reasoning": "<one sentence>", "issues": [<"issue1">, <"issue2">]}

Rules:
- "score": a float between 0.0 and 10.0
- "passed": JSON boolean, exactly true if score >= 6.0, otherwise false (lowercase, no quotes)
- "reasoning": a single sentence with no curly braces or special characters
- "issues": a JSON array of short strings, empty array [] if passed"""

            user_prompt = f"""Object: "{object_description}"
Image 1: original object (may have occlusions or missing parts).
Image 2: generated complete object.

Assess image 2 quality for 3D reconstruction. Reply with only the JSON object, no other text."""

            messages = [
                {
                    "role": "system",
                    "content": [{"type": "text", "text": system_prompt}],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": orig_input},
                        {"type": "image", "image": inpaint_input},
                        {"type": "text", "text": user_prompt},
                    ],
                },
            ]

            # ---- run model and clean text ----
            raw_response_text = self._chat(messages, max_new_tokens=2048)

            # --- DEBUG: save raw response to file ---
            import datetime
            _debug_dir = Path(__file__).parent / "debug_responses"
            _debug_dir.mkdir(exist_ok=True)
            _ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            _debug_path = _debug_dir / f"assess_raw_{_ts}.txt"
            with open(_debug_path, "w", encoding="utf-8") as _f:
                _f.write(raw_response_text)
            print(f"[DEBUG] Raw Qwen response saved to: {_debug_path}")
            # --- END DEBUG ---

            response_text = self._strip_think_block(raw_response_text)

            # remove ```json ... ``` fences if present
            response_text = response_text.strip()
            if response_text.startswith("```json"):
                response_text = response_text[7:]
            if response_text.startswith("```"):
                response_text = response_text[3:]
            if response_text.endswith("```"):
                response_text = response_text[:-3]
            response_text = response_text.strip()

            # Try to extract the JSON object from the text
            first_brace = response_text.find("{")
            last_brace = response_text.rfind("}")
            if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
                json_str = response_text[first_brace:last_brace + 1]
            else:
                json_str = response_text  # fall back

            result = json.loads(json_str)

            if "passed" not in result:
                result["passed"] = result.get("score", 0) >= 6.0
            if "issues" not in result:
                result["issues"] = []

            return result


        except json.JSONDecodeError as e:
            print(f"Error parsing Qwen assessment response: {e}")
            print("Response was:", response_text)
            return {
                "passed": False,
                "score": 0.0,
                "reasoning": "Failed to parse assessment response",
                "issues": ["Assessment parsing error"],
            }
        except Exception as e:
            print(f"Error assessing image quality: {e}")
            return {
                "passed": False,
                "score": 0.0,
                "reasoning": f"Assessment error: {str(e)}",
                "issues": ["Assessment system error"],
            }