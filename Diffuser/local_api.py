"""Local CLI for calling the stable diffusion inpainting/kontext pipeline."""
import argparse
import base64
import json
import io
import sys
from pathlib import Path

from PIL import Image
import numpy as np


def _resolve_inpaint_func():
    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here))
    try:
        from inpaint import inpaint_from_image_and_prompt
        return inpaint_from_image_and_prompt
    except Exception as exc:
        raise RuntimeError("Failed to import inpaint_from_image_and_prompt") from exc


def _load_image(path: Path) -> Image.Image:
    return Image.open(path).convert("RGBA")


def _apply_mask(image: Image.Image, mask_path: Path) -> Image.Image:
    mask = Image.open(mask_path).convert("L")
    if mask.size != image.size:
        mask = mask.resize(image.size, Image.NEAREST)
    mask_arr = np.array(mask)
    alpha = Image.fromarray(255 - mask_arr, mode="L")
    rgba = image.convert("RGBA")
    rgba.putalpha(alpha)
    return rgba


def _serialize_image(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return f"data:image/png;base64,{base64.b64encode(buffer.getvalue()).decode()}"


def main():
    parser = argparse.ArgumentParser(description="Local interface for stable-diffusion inpainting/kontext")
    parser.add_argument("--action", choices=["inpaint", "kontext"], required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--mask", type=Path, default=None)
    parser.add_argument("--prompt", type=str, default="")
    args = parser.parse_args()

    prompt = args.prompt or "high quality, detailed"
    action = args.action
    inpaint_func = _resolve_inpaint_func()

    try:
        if action == "inpaint":
            if args.mask is None or not args.mask.exists():
                raise FileNotFoundError("Mask file required for inpaint action")
            src = _load_image(args.image)
            src = _apply_mask(src, args.mask)
        else:
            src = _load_image(args.image)

        result_img, _ = inpaint_func(src, prompt)
        response = {"status": "ok", "image": _serialize_image(result_img)}
        print(json.dumps(response))
    except Exception as exc:
        print(json.dumps({"status": "error", "error": str(exc)}))
        sys.exit(1)


if __name__ == "__main__":
    main()