"""
Orient-Anything V2 Wrapper for Inference

This module provides a clean inference interface for the Orient-Anything V2 model
using subprocess calls to avoid import conflicts.

Reference: The demo code provided by Orient-Anything V2
"""
import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, Optional, Union

import numpy as np
from PIL import Image

# Get absolute paths
_CURRENT_DIR = Path(__file__).parent.absolute()
_ORIENT_CLI = _CURRENT_DIR / "orient_cli.py"
_CONDA_ENV = "orianyv2"

ORIENT_ANYTHING_V2_AVAILABLE = True


def _run_orient_cli(image_path: str, remove_bg: bool = False, cache_dir: str = "./") -> Optional[Dict]:
    """
    Run Orient-Anything V2 CLI via subprocess
    
    Args:
        image_path: Path to input image
        remove_bg: Whether to remove background
        cache_dir: Cache directory for model weights
        
    Returns:
        Dictionary with azimuth, elevation, roll, confidence or None if failed
    """
    cmd = [
        "conda", "run", "-n", _CONDA_ENV,
        "python", str(_ORIENT_CLI),
        "--image", image_path,
        "--cache-dir", cache_dir,
    ]
    
    if remove_bg:
        cmd.append("--remove-bg")
    
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(_CURRENT_DIR),
            capture_output=True,
            text=True,
        )
        
        # Always print stderr for debugging
        if proc.stderr:
            stderr_text = proc.stderr.strip()
            if stderr_text:
                print(f"[Orient-Anything V2 stderr]\n{stderr_text}")
        
        if proc.returncode != 0:
            print(f"Orient-Anything V2 CLI failed with return code {proc.returncode}")
            print(f"[stdout] {proc.stdout}")
            return None
        
        raw_output = proc.stdout.strip()
        if not raw_output:
            print("Orient-Anything V2 returned empty output")
            return None
        
        # Find JSON in output
        json_start = raw_output.rfind("{")
        json_end = raw_output.rfind("}")
        if json_start != -1 and json_end != -1 and json_end >= json_start:
            json_text = raw_output[json_start:json_end + 1]
        else:
            json_text = raw_output
        
        response = json.loads(json_text)
        
        if response.get("status") != "ok":
            print(f"Orient-Anything V2 error: {response.get('error')}")
            return None
        
        return response
        
    except json.JSONDecodeError as exc:
        print(f"Orient-Anything V2 returned invalid JSON: {exc}")
        return None
    except Exception as exc:
        print(f"Orient-Anything V2 CLI error: {exc}")
        return None


class OrientAnythingV2Predictor:
    """Wrapper class for Orient-Anything V2 orientation prediction using CLI"""
    
    def __init__(self, cache_dir: str = './', remove_background: bool = False):
        """
        Initialize Orient-Anything V2 predictor
        
        Args:
            cache_dir: Directory to cache model weights
            remove_background: Whether to remove background before inference
        """
        self.cache_dir = cache_dir
        self.remove_background = remove_background
        print("Orient-Anything V2 wrapper initialized (CLI mode)")
    
    def predict_orientation(self, image: Image.Image) -> dict:
        """
        Predict object orientation from image
        
        Args:
            image: PIL Image in RGB/RGBA format
            
        Returns:
            Dictionary with keys:
                - azimuth: float (0-360 degrees)
                - elevation: float (-90 to 90 degrees) 
                - roll: float (-180 to 180 degrees)
                - confidence: float (alpha value: 0, 1, 2, or 4)
        """
        if not isinstance(image, Image.Image):
            raise ValueError("Input must be a PIL Image")
        
        # Save image to temporary file
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            tmp_path = tmp.name
            image.convert("RGB").save(tmp_path)
        
        try:
            result = _run_orient_cli(
                image_path=tmp_path,
                remove_bg=self.remove_background,
                cache_dir=self.cache_dir
            )
            
            if result is None:
                return {
                    'azimuth': 0.0,
                    'elevation': 0.0,
                    'roll': 0.0,
                    'confidence': 0
                }
            
            return {
                'azimuth': result.get('azimuth', 0.0),
                'elevation': result.get('elevation', 0.0),
                'roll': result.get('roll', 0.0),
                'confidence': result.get('confidence', 0)
            }
        finally:
            # Clean up temp file
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
    
    def predict_from_numpy(self, image: np.ndarray) -> dict:
        """
        Predict object orientation from numpy array
        
        Args:
            image: Numpy array in RGB format (H, W, 3)
            
        Returns:
            Dictionary with orientation angles and confidence
        """
        pil_image = Image.fromarray(image.astype(np.uint8))
        return self.predict_orientation(pil_image)
    
    def predict_from_path(self, image_path: str) -> dict:
        """
        Predict object orientation from image file path
        
        Args:
            image_path: Path to image file
            
        Returns:
            Dictionary with orientation angles and confidence
        """
        result = _run_orient_cli(
            image_path=image_path,
            remove_bg=self.remove_background,
            cache_dir=self.cache_dir
        )
        
        if result is None:
            return {
                'azimuth': 0.0,
                'elevation': 0.0,
                'roll': 0.0,
                'confidence': 0
            }
        
        return {
            'azimuth': result.get('azimuth', 0.0),
            'elevation': result.get('elevation', 0.0),
            'roll': result.get('roll', 0.0),
            'confidence': result.get('confidence', 0)
        }


def create_orient_anything_v2_predictor(cache_dir: str = './', remove_background: bool = True) -> OrientAnythingV2Predictor:
    """
    Factory function to create Orient-Anything V2 predictor
    
    Args:
        cache_dir: Directory to cache model weights
        remove_background: Whether to remove background before inference
        
    Returns:
        Initialized OrientAnythingV2Predictor
    """
    return OrientAnythingV2Predictor(cache_dir=cache_dir, remove_background=remove_background)
