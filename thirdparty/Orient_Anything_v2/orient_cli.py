"""
Orient-Anything V2 CLI for subprocess calls
Usage: python orient_cli.py --image <path_to_image>
Output: JSON with azimuth, elevation, roll
"""
import argparse
import json
import os
import sys

import numpy as np
from PIL import Image
import torch

# Local imports
from utils.paths import LOCAL_CKPT_PATH, HF_CKPT_PATH
from vision_tower import VGGT_OriAny_Ref
from utils.app_utils import background_preprocess, inf_single_case


def main():
    parser = argparse.ArgumentParser(description="Orient-Anything V2 CLI")
    parser.add_argument("--image", type=str, required=True, help="Path to input image")
    parser.add_argument("--remove-bg", action="store_true", default=False, help="Remove background before inference")
    parser.add_argument("--cache-dir", type=str, default="./", help="Cache directory for model weights")
    args = parser.parse_args()

    # Check image exists
    if not os.path.exists(args.image):
        print(json.dumps({"status": "error", "error": f"Image not found: {args.image}"}))
        sys.exit(1)

    try:
        # Determine dtype
        if torch.cuda.is_available():
            dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
            device = torch.device('cuda')
        else:
            dtype = torch.float32
            device = torch.device('cpu')

        # Load checkpoint
        if os.path.exists(LOCAL_CKPT_PATH):
            ckpt_path = LOCAL_CKPT_PATH
        else:
            from huggingface_hub import hf_hub_download
            ckpt_path = hf_hub_download(
                repo_id="Viglong/OriAnyV2_ckpt",
                filename=HF_CKPT_PATH,
                repo_type="model",
                cache_dir=args.cache_dir,
            )

        # Load model
        model = VGGT_OriAny_Ref(out_dim=900, dtype=dtype, nopretrain=True)
        model.load_state_dict(torch.load(ckpt_path, map_location='cpu'))
        model.eval()
        model = model.to(device)

        # Load and preprocess image
        pil_image = Image.open(args.image).convert("RGB")
        
        if args.remove_bg:
            print("[Orient-Anything V2] Removing background...")
            pil_image = background_preprocess(pil_image, do_remove_background=True)

        # Run inference
        with torch.no_grad():
            ans_dict = inf_single_case(model, pil_image, image_tgt=None)

        # Extract results
        def safe_float(val, default=0.0):
            try:
                return float(val)
            except:
                return default

        az = safe_float(ans_dict.get('ref_az_pred', 0))
        el = safe_float(ans_dict.get('ref_el_pred', 0))
        ro = safe_float(ans_dict.get('ref_ro_pred', 0))
        alpha = int(ans_dict.get('ref_alpha_pred', 1))

        result = {
            "status": "ok",
            "azimuth": az,
            "elevation": el,
            "roll": ro,
            "confidence": alpha
        }
        print(json.dumps(result))

    except Exception as e:
        import traceback
        print(json.dumps({
            "status": "error",
            "error": str(e),
            "traceback": traceback.format_exc()
        }))
        sys.exit(1)


if __name__ == "__main__":
    main()
