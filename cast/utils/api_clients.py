"""
API client wrappers for external services
"""
import base64
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
import asyncio
import mimetypes
from typing import Dict, Any, Optional, List, Union, Tuple
from pathlib import Path

import numpy as np
import requests
import replicate
from httpx import Timeout
from PIL import Image

from ..config.settings import config
from .image_utils import image_to_base64

WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
GROUND_SAM_DIR = Path(__file__).resolve().parents[2] / "thirdparty" / "Grounded-Segment-Anything"
GROUND_SAM_SCRIPT = GROUND_SAM_DIR / "automatic_label_ram_demo.py"
DIFFUSER_ROOT = WORKSPACE_ROOT / "Diffuser"
DIFFUSER_LOCAL_API = DIFFUSER_ROOT / "local_api.py"
QWEN_ROOT = WORKSPACE_ROOT / "Qwen"
QWEN_LOCAL_CLI = QWEN_ROOT / "local_cli.py"
TRIPOSR_ROOT = WORKSPACE_ROOT / "TripoSR"
TRIPOSR_RUN = TRIPOSR_ROOT / "run.py"
DIFFUSER_ENV = "flux"
QWEN_ENV = "qwen_env"
QWEN_PYTHON = os.environ.get("QWEN_PYTHON")
if not QWEN_PYTHON:
    candidate = Path.home() / "miniconda3" / "envs" / QWEN_ENV / "bin" / "python"
    if candidate.exists():
        QWEN_PYTHON = str(candidate)
TRIPOSR_ENV = "TripoSR"
REPLICATE_TIMEOUT = Timeout(
    10080.0,  # default timeout
    read=10080.0,  # 3 hour minutes read timeout
    write=600.0,  # write timeout
    connect=600.0,  # connect timeout
    pool=600.0  # pool timeout
)


def _is_data_url(value: str) -> bool:
    return isinstance(value, str) and value.startswith("data:") and ";base64," in value


def _save_data_url_to_file(data_url: str, destination: Path) -> None:
    header, b64data = data_url.split(",", 1)
    destination.write_bytes(base64.b64decode(b64data))


def _normalize_array(arr: np.ndarray) -> np.ndarray:
    array = np.array(arr)
    if array.dtype != np.uint8:
        array = np.clip(array, 0, 255).astype(np.uint8)
    return array


def _ensure_image_path(image: Union[np.ndarray, str], tmp_dir: Path, prefix: str) -> Tuple[Path, bool]:
    tmp_dir.mkdir(parents=True, exist_ok=True)

    if isinstance(image, np.ndarray):
        array = _normalize_array(image)
        dest = tmp_dir / f"{prefix}.png"
        if array.ndim == 2:
            Image.fromarray(array, mode="L").save(dest)
        elif array.ndim == 3 and array.shape[2] == 4:
            Image.fromarray(array, mode="RGBA").save(dest)
        else:
            Image.fromarray(array[..., :3], mode="RGB").save(dest)
        return dest, True

    if isinstance(image, str):
        candidate = image.strip()
        if _is_data_url(candidate):
            dest = tmp_dir / f"{prefix}.png"
            _save_data_url_to_file(candidate, dest)
            return dest, True
        if os.path.isfile(candidate):
            return Path(candidate), False
        if candidate.startswith("http://") or candidate.startswith("https://"):
            response = requests.get(candidate, timeout=30)
            response.raise_for_status()
            dest = tmp_dir / f"{prefix}.png"
            dest.write_bytes(response.content)
            return dest, True
        raise ValueError(f"Unable to interpret image string: {candidate}")

    raise ValueError(f"Unsupported image type: {type(image)}")


def _path_to_data_url(path: Path) -> str:
    ext = path.suffix.lower().lstrip(".") or "png"
    if ext == "jpg":
        ext = "jpeg"
    with path.open("rb") as f:
        data = f.read()
    return f"data:image/{ext};base64,{base64.b64encode(data).decode('ascii')}"


def _run_diffuser_action(action: str, image: Union[np.ndarray, str], prompt: str = "", mask: Optional[Union[np.ndarray, str]] = None) -> Optional[str]:
    if action == "inpaint" and mask is None:
        print("Diffuser inpainting requires a mask.")
        return None

    with tempfile.TemporaryDirectory() as tmpdir:
        temp_path = Path(tmpdir)
        image_path, _ = _ensure_image_path(image, temp_path, f"{action}_image")
        mask_path = None
        if mask is not None:
            mask_path, _ = _ensure_image_path(mask, temp_path, f"{action}_mask")

        cmd = [
            "conda", "run", "-n", DIFFUSER_ENV,
            "python", str(DIFFUSER_LOCAL_API),
            "--action", action,
            "--image", str(image_path)
        ]

        if mask_path is not None:
            cmd += ["--mask", str(mask_path)]
        if prompt:
            cmd += ["--prompt", prompt]

        try:
            proc = subprocess.run(cmd, cwd=DIFFUSER_ROOT, capture_output=True, text=True, check=True)
            payload = json.loads(proc.stdout)
        except subprocess.CalledProcessError as exc:
            print(f"Diffuser {action} failed: {exc.stderr.strip()}")
            return None
        except json.JSONDecodeError as exc:
            print(f"Diffuser {action} returned invalid JSON: {exc}")
            print(proc.stdout)
            return None

        if payload.get("status") != "ok":
            print(f"Diffuser {action} error: {payload.get('error')}")
            return None

        return payload.get("image")


class ReplicateClient:
    """Local wrapper that routes Kontext generation through the Flux/Diffuser CLI."""

    def __init__(self, prompt_template: str = "complete the image"):
        self.prompt_template = prompt_template

    def run_kontext_generation(self, image: Union[np.ndarray, str], prompt: str = "") -> Optional[io.BytesIO]:
        """Run the local Kontext generator and return the result as a file-like object."""

        prompt_text = prompt or self.prompt_template
        result = _run_diffuser_action("kontext", image, prompt=prompt_text)
        if not result:
            return None
        try:
            header, encoded = result.split(",", 1)
            decoded = base64.b64decode(encoded)
            return io.BytesIO(decoded)
        except Exception as exc:
            print(f"Failed to parse Kontext generation output: {exc}")
            return None


class Tripo3DClient:
    """Local wrapper that runs TripoSR locally for 3D mesh generation."""

    def __init__(self):
        self.tasks: Dict[str, Dict[str, Any]] = {}

    def _write_image_to_file(self, image: Union[np.ndarray, str, Path], tmp_dir: Path) -> Path:
        if isinstance(image, np.ndarray):
            array = _normalize_array(image)
            dest = tmp_dir / "input.png"
            Image.fromarray(array).save(dest)
            return dest

        if isinstance(image, Path):
            return image

        if isinstance(image, str):
            candidate = image.strip()
            if os.path.isfile(candidate):
                return Path(candidate)
            if _is_data_url(candidate):
                dest = tmp_dir / "input.png"
                _save_data_url_to_file(candidate, dest)
                return dest
            raise ValueError(f"Unable to resolve image path: {candidate}")

        raise ValueError("Unsupported image type for Tripo3DClient")

    def upload_image(self, image: Union[np.ndarray, str, Path]) -> str:
        tmp_dir = Path(tempfile.mkdtemp(prefix="tripo_upload_"))
        img_path = self._write_image_to_file(image, tmp_dir)
        return str(img_path)

    def create_3d_model(self, file_token: str) -> str:
        job_id = str(uuid.uuid4())
        output_dir = Path(tempfile.mkdtemp(prefix="tripo_job_"))
        cmd = [
            "conda", "run", "-n", TRIPOSR_ENV,
            "python", str(TRIPOSR_RUN),
            file_token,
            "--output-dir", str(output_dir),
            "--model-save-format", "obj",
        ]

        try:
            subprocess.run(cmd, cwd=TRIPOSR_ROOT, check=True, capture_output=True, text=True)
        except subprocess.CalledProcessError as exc:
            print(f"TripoSR failed: {exc.stderr.strip()}")
            self.tasks[job_id] = {"status": "failed", "error": exc.stderr}
            return job_id

        mesh_path = output_dir / "0" / "mesh.obj"
        self.tasks[job_id] = {"status": "succeeded", "mesh_path": mesh_path}
        return job_id

    def wait_for_completion(self, task_id: str, timeout: int = 600) -> Dict[str, Any]:
        task = self.tasks.get(task_id)
        if not task:
            raise ValueError(f"Unknown Tripo3D task: {task_id}")

        if task.get("status") == "failed":
            raise Exception(task.get("error", "TripoSR job failed"))

        mesh_path = task.get("mesh_path")
        if mesh_path is None or not mesh_path.exists():
            raise FileNotFoundError("TripoSR output mesh not found")

        return {"status": "success", "result": {"pbr_model": {"url": str(mesh_path)}}}

    def download_model(self, download_url: str, output_path: Path) -> bool:
        try:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(download_url, output_path)
            return True
        except Exception as exc:
            print(f"Failed to copy TripoSR mesh: {exc}")
            return False


def _run_qwen_cli(method: str, payload: Dict[str, Any]) -> Optional[Any]:
    fd, tmp_path = tempfile.mkstemp(suffix=".json")
    os.close(fd)
    payload_path = Path(tmp_path)
    with payload_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)

    python_bin = QWEN_PYTHON if QWEN_PYTHON and Path(QWEN_PYTHON).exists() else None
    if python_bin:
        cmd = [
            python_bin,
            str(QWEN_LOCAL_CLI),
            "--method", method,
            "--payload", str(payload_path),
        ]
    else:
        cmd = [
            "conda", "run", "-n", QWEN_ENV,
            "python", str(QWEN_LOCAL_CLI),
            "--method", method,
            "--payload", str(payload_path)
        ]

    env = os.environ.copy()
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    proc = None
    try:
        proc = subprocess.run(
            cmd,
            cwd=QWEN_ROOT,
            capture_output=True,
            text=True,
            check=True,
            env=env,
        )
        if proc.stderr:
            stderr_text = proc.stderr.strip()
            if stderr_text:
                print(f"[Qwen CLI stderr] {stderr_text}")
        raw_output = proc.stdout.strip()
        if raw_output:
            print(f"[_run_qwen_cli] raw_output startswith {raw_output[:120]}")
        if not raw_output:
            raise json.JSONDecodeError("empty response", raw_output, 0)
        json_start = raw_output.find("{")
        json_end = raw_output.rfind("}")
        if json_start != -1 and json_end != -1 and json_end >= json_start:
            json_text = raw_output[json_start:json_end + 1]
        else:
            json_text = raw_output
        response = json.loads(json_text)
    except subprocess.CalledProcessError as exc:
        stderr_text = exc.stderr.strip() if exc.stderr else ""
        print(f"Qwen CLI {method} failed: {stderr_text}")
        return None
    except json.JSONDecodeError as exc:
        print(f"Qwen CLI {method} returned invalid JSON: {exc}")
        if proc is not None:
            print(proc.stdout)
            if proc.stderr:
                print(proc.stderr)
        return None
    finally:
        try:
            payload_path.unlink()
        except OSError:
            pass

    if response.get("status") != "ok":
        print(f"Qwen CLI {method} error: {response.get('error')}")
        return None

    return response.get("result")


class QwenVLClient:
    """Qwen-VL wrapper that routes requests through the local CLI"""

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key

    def analyze_scene_graph(self, image: Union[np.ndarray, str], system_prompt: str, user_prompt: str) -> str:
        payload = {
            "image": image_to_base64(image),
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
        }
        result = _run_qwen_cli("analyze_scene_graph", payload)
        return result or ""

    def analyze_image(self, image: Union[np.ndarray, str], system_prompt: str, user_prompt: str) -> str:
        payload = {
            "image": image_to_base64(image),
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
        }
        result = _run_qwen_cli("analyze_image", payload)
        return result or ""

    def filter_detections(
        self,
        masked_image: Union[np.ndarray, str],
        detection_data: Dict[str, Any],
        annotated_image: Optional[Union[np.ndarray, str]] = None,
    ) -> str:
        payload = {
            "masked_image": image_to_base64(masked_image),
            "detection_data": detection_data,
        }
        if annotated_image is not None:
            payload["annotated_image"] = image_to_base64(annotated_image)
        result = _run_qwen_cli("filter_detections", payload)
        return result or ""

    def run_qwen_image_edit(self,
                            image: Union[np.ndarray, str],
                            prompt: str = "Inpaint the image from visible parts") -> Optional[str]:
        payload = {
            "image": image_to_base64(image),
            "prompt": prompt,
        }
        return _run_qwen_cli("run_qwen_image_edit", payload)

    def _encode_file_for_qwen(self, file_path: str) -> str:
        mime_type, _ = mimetypes.guess_type(file_path)
        if not mime_type or not mime_type.startswith("image/"):
            raise ValueError("Unsupported or unrecognizable image format")

        with open(file_path, "rb") as image_file:
            encoded_string = base64.b64encode(image_file.read()).decode("utf-8")

        return f"data:{mime_type};base64,{encoded_string}"

    def assess_inpainted_quality(self,
                                 original_image: Union[np.ndarray, str],
                                 inpainted_image: Union[np.ndarray, str],
                                 object_description: str) -> Dict[str, Any]:
        payload = {
            "original_image": image_to_base64(original_image),
            "inpainted_image": image_to_base64(inpainted_image),
            "object_description": object_description,
        }
        result = _run_qwen_cli("assess_inpainted_quality", payload)
        if isinstance(result, dict):
            if "passed" not in result:
                result["passed"] = result.get("score", 0) >= 6.0
            if "issues" not in result:
                result["issues"] = []
            return result
        return {
            "passed": False,
            "score": 0.0,
            "reasoning": "Assessment failed or returned invalid response",
            "issues": ["Assessment error"]
        }


class TrellisClient:
    """Wrapper for TRELLIS 3D generation via Replicate with async and sync support"""

    def __init__(self, api_token: Optional[str] = None, base_url: Optional[str] = None):
        self.api_token = api_token or config.api.replicate_token
        self.base_url = base_url  # No default - None means use Replicate

        # Determine if this is a local deployment
        self.is_local = self._is_local_deployment(self.base_url) if self.base_url else False

        if self.is_local:
            self.client = replicate.Client(api_token=self.api_token, base_url=self.base_url, timeout=300)
            print(f"TrellisClient initialized for local deployment at {self.base_url}")
        else:
            self.client = replicate.Client(api_token=self.api_token, timeout=300)
            print("TrellisClient initialized for remote Replicate deployment")

        self.model_version = "firtoz/trellis:e8f6c45206993f297372f5436b90350817bd9b4a0d52d2a76df50c1c8afa2b3c"

    def _is_local_deployment(self, base_url: str) -> bool:
        """
        Determine if the base_url points to a local deployment
        
        Args:
            base_url: The base URL to check
            
        Returns:
            True if it's a local deployment, False otherwise
        """
        if not base_url:
            return False

        # Extract hostname from URL
        import urllib.parse
        parsed = urllib.parse.urlparse(base_url)
        hostname = parsed.hostname

        if not hostname:
            return False

        # Check for local IP patterns
        local_patterns = ["localhost", "127.0.0.1", "0.0.0.0"]

        # Check for private IP ranges (192.168.x.x, 10.x.x.x, 172.16-31.x.x)
        if hostname.startswith("192.168.") or hostname.startswith("10."):
            return True

        # Check 172.16.0.0 to 172.31.255.255 range
        if hostname.startswith("172."):
            try:
                second_octet = int(hostname.split('.')[1])
                if 16 <= second_octet <= 31:
                    return True
            except (ValueError, IndexError):
                pass

        return hostname in local_patterns

    def create_trellis_input(self,
                             image: Union[np.ndarray, str],
                             texture_size: int = 1024,
                             mesh_simplify: float = 0.9,
                             ss_sampling_steps: int = 12,
                             slat_sampling_steps: int = 12,
                             generate_model: bool = True,
                             generate_color: bool = False,
                             save_gaussian_ply: bool = False) -> Dict[str, Any]:
        """
        Create input dictionary for TRELLIS model
        
        Args:
            image: Input image as numpy array or base64 string
            texture_size: Texture resolution (default: 1024)
            mesh_simplify: Mesh simplification ratio (default: 0.9)
            ss_sampling_steps: Sampling steps for sparse structure (default: 12)
            slat_sampling_steps: Sampling steps for SLAT (default: 12)
            generate_model: Whether to generate 3D model (default: True)
            generate_color: Whether to generate color texture (default: False)
            save_gaussian_ply: Whether to save Gaussian PLY (default: False)
            
        Returns:
            Input dictionary for TRELLIS model
        """
        if isinstance(image, np.ndarray):
            image_b64 = image_to_base64(image)
        else:
            image_b64 = image

        return {
            "images": [image_b64],
            "texture_size": texture_size,
            "mesh_simplify": mesh_simplify,
            "generate_model": generate_model,
            "save_gaussian_ply": save_gaussian_ply,
            "ss_sampling_steps": ss_sampling_steps,
            "slat_sampling_steps": slat_sampling_steps,
            "generate_color": generate_color,
        }

    async def generate_3d_async(self, image: Union[np.ndarray, str], **kwargs) -> str:
        """
        Generate 3D model asynchronously using TRELLIS
        
        Args:
            image: Input image
            **kwargs: Additional parameters for TRELLIS
            
        Returns:
            Prediction ID for tracking the job
        """
        input_data = self.create_trellis_input(image, **kwargs)

        try:
            # Create async prediction
            prediction = await self.client.predictions.async_create(version=self.model_version, input=input_data)

            print(f"Started TRELLIS 3D generation with prediction ID: {prediction.id}")
            return prediction.id

        except Exception as e:
            print(f"Error starting TRELLIS generation: {e}")
            return ""

    def generate_3d_sync(self, image: Union[np.ndarray, str], **kwargs) -> Optional[Dict[str, Any]]:
        """
        Generate 3D model synchronously using TRELLIS (for local deployments)
        
        Args:
            image: Input image
            **kwargs: Additional parameters for TRELLIS
            
        Returns:
            Result dictionary with model file URL or None if failed
        """
        if not self.is_local:
            raise RuntimeError(
                "Synchronous generation is only supported for local deployments. Use generate_3d_async for remote deployments."
            )

        input_data = self.create_trellis_input(image, **kwargs)

        try:
            print("Starting synchronous TRELLIS 3D generation...")
            start_time = time.time()

            # Run synchronous prediction for local deployment
            output = self.client.run(self.model_version, input=input_data)

            end_time = time.time()
            print(f"TRELLIS generation completed in {end_time - start_time:.2f} seconds")

            return {"output": output}

        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"Error in synchronous TRELLIS generation: {e}")
            return None

    async def get_prediction_status(self, prediction_id: str) -> Dict[str, Any]:
        """
        Get the status of an async prediction
        
        Args:
            prediction_id: The prediction ID to check
            
        Returns:
            Dictionary with prediction status and results
        """
        try:
            prediction = await replicate.predictions.async_get(prediction_id)
            return {
                "id": prediction.id,
                "status": prediction.status,
                "output": prediction.output,
                "error": prediction.error,
                "logs": prediction.logs
            }
        except Exception as e:
            print(f"Error getting prediction status: {e}")
            return {"status": "error", "error": str(e)}

    async def wait_for_completion_async(self,
                                        prediction_id: str,
                                        timeout: int = 600,
                                        check_interval: int = 5) -> Dict[str, Any]:
        """
        Wait for async prediction to complete
        
        Args:
            prediction_id: The prediction ID to wait for
            timeout: Maximum time to wait in seconds
            check_interval: How often to check status in seconds
            
        Returns:
            Final prediction result
        """
        start_time = time.time()

        while time.time() - start_time < timeout:
            status = await self.get_prediction_status(prediction_id)

            if status["status"] == "succeeded":
                return status
            elif status["status"] == "failed":
                raise Exception(f"TRELLIS generation failed: {status.get('error', 'Unknown error')}")
            elif status["status"] == "canceled":
                raise Exception("TRELLIS generation was canceled")

            await asyncio.sleep(check_interval)

        raise TimeoutError(f"TRELLIS generation did not complete within {timeout} seconds")

    async def batch_generate_async(self, images: List[Union[np.ndarray, str]], **kwargs) -> List[str]:
        """
        Start multiple async 3D generations
        
        Args:
            images: List of input images
            **kwargs: Additional parameters for TRELLIS
            
        Returns:
            List of prediction IDs
        """
        prediction_ids = []

        for i, image in enumerate(images):
            print(f"Starting generation {i+1}/{len(images)}")
            pred_id = await self.generate_3d_async(image, **kwargs)
            if pred_id:
                prediction_ids.append(pred_id)

            # Small delay to avoid overwhelming the API
            await asyncio.sleep(0.5)

        print(f"Started {len(prediction_ids)} async TRELLIS generations")
        return prediction_ids

    async def collect_results_async(self,
                                    prediction_ids: List[str],
                                    obj_ids: List[int],
                                    output_dir: Optional[Path] = None) -> List[Optional[str]]:
        """
        Collect results from multiple async predictions
        
        Args:
            prediction_ids: List of prediction IDs to collect
            output_dir: Optional directory to save downloaded models
            
        Returns:
            List of model file paths (None for failed generations)
        """
        results = []

        # Wait for all predictions to complete
        tasks = [self.wait_for_completion_async(pred_id) for pred_id in prediction_ids]
        completed_results = await asyncio.gather(*tasks, return_exceptions=True)

        # Process results and download models
        for i, (pred_id, result) in enumerate(zip(prediction_ids, completed_results)):
            if isinstance(result, Exception):
                print(f"Generation {i+1} failed: {result}")
                results.append(None)
                continue

            try:
                if result["output"] and "model_file" in result["output"]:
                    model_url = result["output"]["model_file"]

                    if output_dir:
                        model_path = output_dir / f"object_{obj_ids[i]}_trellis.obj"
                        if await self._download_model_async(model_url, model_path):
                            results.append(str(model_path))
                        else:
                            results.append(None)
                    else:
                        results.append(model_url)
                else:
                    print(f"No model file in result for prediction {pred_id}")
                    results.append(None)

            except Exception as e:
                print(f"Error processing result for prediction {pred_id}: {e}")
                results.append(None)

        successful = sum(1 for r in results if r is not None)
        print(f"Collected {successful}/{len(prediction_ids)} successful TRELLIS results")

        return results

    def batch_generate_sync(self,
                            images: List[Union[np.ndarray, str]],
                            obj_ids: List[int],
                            output_dir: Optional[Path] = None,
                            **kwargs) -> List[Optional[str]]:
        """
        Generate multiple 3D models synchronously (for local deployments)
        
        Args:
            images: List of input images
            output_dir: Optional directory to save downloaded models
            **kwargs: Additional parameters for TRELLIS
            
        Returns:
            List of model file paths (None for failed generations)
        """
        if not self.is_local:
            raise RuntimeError("Synchronous batch generation is only supported for local deployments.")

        results = []

        for i, image in enumerate(images):
            print(f"Processing image {i+1}/{len(images)} synchronously...")

            result = self.generate_3d_sync(image, **kwargs)

            if result and result["output"] and "model_file" in result["output"]:
                model_url = result["output"]["model_file"]

                if output_dir:
                    model_path = output_dir / f"object_{obj_ids[i]}_trellis.obj"
                    try:
                        with open(model_path, "wb") as f:
                            f.write(model_url.read())
                        if os.path.exists(model_path):
                            results.append(str(model_path))
                        else:
                            results.append(None)
                    except Exception as download_error:
                        print(f"Failed to download model for image {i+1}: {download_error}")
                        results.append(None)
                else:
                    results.append(model_url)
            else:
                print(f"Failed to generate model for image {i+1}")
                results.append(None)

            # Small delay between requests to be respectful
            time.sleep(1)

        successful = sum(1 for r in results if r is not None)
        print(f"Completed synchronous batch generation: {successful}/{len(images)} successful")

        return results

    async def _download_model_async(self, model_url: str, output_path: Path) -> bool:
        """
        Download model file asynchronously
        
        Args:
            model_url: URL of the model file
            output_path: Local path to save the model
            
        Returns:
            True if successful, False otherwise
        """
        try:
            import aiohttp

            output_path.parent.mkdir(parents=True, exist_ok=True)

            async with aiohttp.ClientSession() as session:
                async with session.get(model_url) as response:
                    if response.status == 200:
                        with open(output_path, 'wb') as f:
                            async for chunk in response.content.iter_chunked(8192):
                                f.write(chunk)
                        print(f"Downloaded TRELLIS model to: {output_path}")
                        return True
                    else:
                        print(f"Failed to download model: HTTP {response.status}")
                        return False

        except ImportError:
            print("aiohttp not available, falling back to sync download")
            return self._download_model_sync(model_url, output_path)
        except Exception as e:
            print(f"Error downloading model: {e}")
            return False

    def _download_model_sync(self, model_url: str, output_path: Path) -> bool:
        """
        Download model file synchronously (fallback)
        
        Args:
            model_url: URL of the model file
            output_path: Local path to save the model
            
        Returns:
            True if successful, False otherwise
        """
        try:
            output_path.parent.mkdir(parents=True, exist_ok=True)

            response = requests.get(model_url)
            response.raise_for_status()

            with open(output_path, 'wb') as f:
                f.write(response.content)

            print(f"Downloaded TRELLIS model to: {output_path}")
            return True

        except Exception as e:
            print(f"Error downloading model: {e}")
            return False


class Hunyuan3DClient:
    """Wrapper for Hunyuan3D-Omni geometry generation with point cloud conditioning"""

    def __init__(self, repo_id: str = "tencent/Hunyuan3D-Omni", use_ema: bool = False, fast_decode: bool = False):
        """
        Initialize Hunyuan3D-Omni client
        
        Args:
            repo_id: HuggingFace model repository ID
            use_ema: Use EMA model for inference
            fast_decode: Use FlashVDM for faster decoding
        """
        self.repo_id = repo_id
        self.use_ema = use_ema
        self.fast_decode = fast_decode
        self.pipeline = None
        self.device = "cuda" if os.environ.get("CUDA_VISIBLE_DEVICES") else "cpu"

    def load_model(self):
        """Load the Hunyuan3D-Omni pipeline"""
        if self.pipeline is not None:
            return True

        try:
            import sys
            import warnings
            warnings.filterwarnings('ignore')

            # Add thirdparty paths
            hunyuan_omni_path = Path(__file__).parent.parent.parent / "thirdparty" / "Hunyuan3D-Omni"
            if str(hunyuan_omni_path) not in sys.path:
                sys.path.insert(0, str(hunyuan_omni_path))

            from hy3dshape.pipelines import Hunyuan3DOmniSiTFlowMatchingPipeline

            print(f"Loading Hunyuan3D-Omni from {self.repo_id}...")
            self.pipeline = Hunyuan3DOmniSiTFlowMatchingPipeline.from_pretrained(self.repo_id,
                                                                                 fast_decode=self.fast_decode)
            print("Hunyuan3D-Omni model loaded successfully")
            return True

        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"Error loading Hunyuan3D-Omni model: {e}")
            return False

    def normalize_point_cloud(self, points: np.ndarray, scale: float = 0.98) -> np.ndarray:
        """
        Normalize point cloud to fit within [-scale, scale] range
        
        Args:
            points: Point cloud array (N, 3)
            scale: Target scale range
            
        Returns:
            Normalized point cloud
        """
        # Calculate bounding box
        bbox_min = points.min(axis=0)
        bbox_max = points.max(axis=0)
        center = (bbox_max + bbox_min) / 2
        max_dim = (bbox_max - bbox_min).max()

        # Apply centering and scaling
        normalized = (points - center) / max_dim * 2 * scale
        return normalized

    def generate_mesh(self,
                      image: Union[np.ndarray, str, Path],
                      point_cloud: Optional[np.ndarray] = None,
                      num_inference_steps: int = 50,
                      octree_resolution: int = 512,
                      mc_level: float = 0,
                      guidance_scale: float = 4.5,
                      seed: int = 1234) -> Dict[str, Any]:
        """
        Generate 3D mesh from image with optional point cloud conditioning
        
        Args:
            image: Input image (numpy array, file path, or PIL Image)
            point_cloud: Optional point cloud for conditioning (N, 3)
            num_inference_steps: Number of denoising steps
            octree_resolution: 3D resolution for octree representation
            mc_level: Marching cubes iso-level
            guidance_scale: Classifier-free guidance strength
            seed: Random seed for reproducibility
            
        Returns:
            Dictionary containing:
            - mesh: Generated trimesh object
            - sampled_point: Sampled point cloud
        """
        if self.pipeline is None:
            if not self.load_model():
                raise RuntimeError("Failed to load Hunyuan3D-Omni model")

        import torch

        # Prepare image path
        if isinstance(image, np.ndarray):
            # Save to temporary file
            from PIL import Image as PILImage
            pil_image = PILImage.fromarray(image)
            temp_path = Path("/tmp/hunyuan_input.png")
            pil_image.save(temp_path)
            image_path = str(temp_path)
        elif isinstance(image, Path):
            image_path = str(image)
        else:
            image_path = image

        # Prepare point cloud if provided
        point_tensor = None
        if point_cloud is not None:
            # Normalize point cloud
            normalized_pc = self.normalize_point_cloud(point_cloud, scale=0.98)
            point_tensor = torch.FloatTensor(normalized_pc).unsqueeze(0)
            point_tensor = point_tensor.to(self.pipeline.device).to(self.pipeline.dtype)
            print(f"Using point cloud conditioning: {point_tensor.shape}")

        # Run inference
        try:
            if point_tensor is not None:
                result = self.pipeline(
                    image=image_path,
                    point=point_tensor,
                    num_inference_steps=num_inference_steps,
                    octree_resolution=octree_resolution,
                    mc_level=mc_level,
                    guidance_scale=guidance_scale,
                    generator=torch.Generator(self.device).manual_seed(seed),
                )
            else:
                # Generate without point cloud conditioning
                result = self.pipeline(
                    image=image_path,
                    num_inference_steps=num_inference_steps,
                    octree_resolution=octree_resolution,
                    mc_level=mc_level,
                    guidance_scale=guidance_scale,
                    generator=torch.Generator(self.device).manual_seed(seed),
                )

            mesh = result['shapes'][0][0]
            sampled_point = result['sampled_point'][0]

            return {'mesh': mesh, 'sampled_point': sampled_point}

        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"Error generating mesh with Hunyuan3D-Omni: {e}")
            return None

    def postprocess_mesh(self, mesh) -> Any:
        """Apply post-processing to clean up mesh"""
        try:
            import sys
            hunyuan_omni_path = Path(__file__).parent.parent.parent / "thirdparty" / "Hunyuan3D-Omni"
            if str(hunyuan_omni_path) not in sys.path:
                sys.path.insert(0, str(hunyuan_omni_path))

            from hy3dshape.postprocessors import FloaterRemover, DegenerateFaceRemover

            mesh = FloaterRemover()(mesh)
            mesh = DegenerateFaceRemover()(mesh)
            return mesh
        except Exception as e:
            print(f"Warning: Post-processing failed: {e}")
            return mesh


class Hunyuan3DPaintClient:
    """Wrapper for Hunyuan3D-2.1 texture painting"""

    def __init__(self, max_num_view: int = 6, resolution: int = 1024):
        """
        Initialize Hunyuan3D Paint client
        
        Args:
            max_num_view: Maximum number of views for texture generation
            resolution: Resolution for texture generation
        """
        self.max_num_view = max_num_view
        self.resolution = resolution
        self.pipeline = None

    def load_model(self):
        """Load the Hunyuan3D Paint pipeline"""
        if self.pipeline is not None:
            return True

        try:
            import sys
            import warnings
            warnings.filterwarnings('ignore')

            # Add thirdparty paths
            hunyuan_paint_path = Path(__file__).parent.parent.parent / "thirdparty" / "Hunyuan3D-2.1"
            hunyuan_paint_dr_path = Path(__file__).parent.parent.parent / "thirdparty" / "Hunyuan3D-2.1" / "hy3dpaint"
            if str(hunyuan_paint_path) not in sys.path:
                sys.path.insert(0, str(hunyuan_paint_path))
                sys.path.insert(0, str(hunyuan_paint_dr_path))

            from hy3dpaint.textureGenPipeline import Hunyuan3DPaintPipeline, Hunyuan3DPaintConfig

            print("Loading Hunyuan3D Paint pipeline...")
            config = Hunyuan3DPaintConfig(max_num_view=self.max_num_view, resolution=self.resolution)
            self.pipeline = Hunyuan3DPaintPipeline(config=config)
            print("Hunyuan3D Paint model loaded successfully")
            return True

        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"Error loading Hunyuan3D Paint model: {e}")
            return False

    def generate_texture(self,
                         mesh_path: Union[str, Path],
                         image: Union[np.ndarray, str, Path],
                         output_path: Optional[Union[str, Path]] = None,
                         use_remesh: bool = True,
                         save_glb: bool = True) -> Optional[str]:
        """
        Generate texture for 3D mesh from reference image
        
        Args:
            mesh_path: Path to input mesh (GLB or OBJ)
            image: Reference image for texture (numpy array, file path, or PIL Image)
            output_path: Optional output path for textured mesh
            use_remesh: Whether to remesh the input mesh
            save_glb: Whether to save as GLB format
            
        Returns:
            Path to textured mesh file if successful, None otherwise
        """
        if self.pipeline is None:
            if not self.load_model():
                raise RuntimeError("Failed to load Hunyuan3D Paint model")

        # Prepare image
        if isinstance(image, np.ndarray):
            from PIL import Image as PILImage
            image = PILImage.fromarray(image)
        elif isinstance(image, (str, Path)):
            from PIL import Image as PILImage
            image = PILImage.open(image)

        # Prepare paths
        mesh_path = str(mesh_path)
        if output_path is None:
            mesh_dir = Path(mesh_path).parent
            output_path = mesh_dir / "textured_mesh.obj"
        output_path = str(output_path)

        try:
            result_path = self.pipeline(mesh_path=mesh_path,
                                        image_path=image,
                                        output_mesh_path=output_path,
                                        use_remesh=use_remesh,
                                        save_glb=save_glb)

            print(f"Texture generation complete: {result_path}")
            return result_path

        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"Error generating texture with Hunyuan3D Paint: {e}")
            return None
