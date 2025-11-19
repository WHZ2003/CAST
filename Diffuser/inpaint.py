from diffusers import (
    StableDiffusionImg2ImgPipeline,
    StableDiffusionInpaintPipeline,
)
from pathlib import Path
from PIL import Image
import numpy as np
import torch

device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if device == "cuda" else torch.float32

MODEL_CANDIDATES = [
    "runwayml/stable-diffusion-inpainting",  # SD 1.5 inpainting (open)
    "botp/stable-diffusion-v1-5-inpainting",  # community mirror
]

pipe_inpaint: StableDiffusionInpaintPipeline | StableDiffusionImg2ImgPipeline | None = None

for model_id in MODEL_CANDIDATES:
    try:
        print(f"Trying to load {model_id}...")
        pipe_inpaint = StableDiffusionInpaintPipeline.from_pretrained(
            model_id,
            torch_dtype=dtype,
            safety_checker=None,
        )
        print(f"✓ Successfully loaded {model_id}")
        break
    except Exception as err:
        print(f"✗ Failed to load {model_id}: {err}")

if pipe_inpaint is None:
    print("Falling back to img2img mode with base SD 1.5 (no explicit mask support).")
    pipe_inpaint = StableDiffusionImg2ImgPipeline.from_pretrained(
        "runwayml/stable-diffusion-v1-5",
        torch_dtype=dtype,
        safety_checker=None,
    )

pipe_inpaint = pipe_inpaint.to(device)

if hasattr(pipe_inpaint, "enable_xformers_memory_efficient_attention"):
    try:
        pipe_inpaint.enable_xformers_memory_efficient_attention()
    except Exception:
        pass

if hasattr(pipe_inpaint, "enable_vae_tiling"):
    try:
        pipe_inpaint.enable_vae_tiling()
    except Exception:
        pass

SUPPORTS_MASK = isinstance(pipe_inpaint, StableDiffusionInpaintPipeline)

OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)


def inpaint_from_image_and_prompt(image: Image.Image, prompt: str):
    """
    image: PIL.Image (preferably RGBA, with transparency where content is missing)
    prompt: text prompt to guide inpainting
    returns: PIL.Image with inpainted result
    """

    # ---- 0. Add padding so the model can center the sofa and not touch edges ----
    rgba_orig = image.convert("RGBA")
    orig_w, orig_h = rgba_orig.size

    pad_ratio = 0.25  # 25% padding on each side to guarantee margins
    pad_w = int(orig_w * pad_ratio)
    pad_h = int(orig_h * pad_ratio)

    padded_w = orig_w + 2 * pad_w
    padded_h = orig_h + 2 * pad_h

    # transparent RGBA canvas (we'll make RGB white later)
    padded_rgba = Image.new("RGBA", (padded_w, padded_h), (255, 255, 255, 0))
    padded_rgba.paste(rgba_orig, (pad_w, pad_h), rgba_orig)

    # ===== 1. Build mask from alpha channel (on padded image) =====
    alpha = np.array(padded_rgba.split()[-1])

    # white (255) = inpaint area, black (0) = keep
    mask_array = (alpha < 255).astype("uint8") * 255

    # Slight dilation to avoid seams
    dilated = mask_array.copy()
    h, w = mask_array.shape
    for y in range(1, h - 1):
        for x in range(1, w - 1):
            if mask_array[y-1:y+2, x-1:x+2].max() == 255:
                dilated[y, x] = 255
    mask_array = dilated

    mask = Image.fromarray(mask_array, mode="L")

    # Base image: white background + fragments
    base_rgb = Image.new("RGB", (padded_w, padded_h), (255, 255, 255))
    base_rgb.paste(padded_rgba.convert("RGB"), (0, 0), padded_rgba)

    # Make dimensions multiples of 8
    proc_w = ((padded_w + 7) // 8) * 8
    proc_h = ((padded_h + 7) // 8) * 8

    if (proc_w, proc_h) != (padded_w, padded_h):
        base_for_pipe = base_rgb.resize((proc_w, proc_h), Image.LANCZOS)
        mask_for_pipe = mask.resize((proc_w, proc_h), Image.NEAREST)
    else:
        base_for_pipe = base_rgb
        mask_for_pipe = mask

    # ===== 2. Run diffusion pipeline =====
    negative_prompt = (
        "multiple sofas, extra chairs, people, pillows, blankets, throws, "
        "decorations, room interior, wall, floor, wooden floor, background "
        "textures, gradients, text, watermark, logo, cropped, cut off edges, "
        "sofa touching the image border, partial sofa"
    )

    if SUPPORTS_MASK:
        result = pipe_inpaint(
            prompt=prompt,
            negative_prompt=negative_prompt,
            image=base_for_pipe,
            mask_image=mask_for_pipe,
            strength=0.95,        # strong rewrite of masked/background areas
            guidance_scale=9.0,   # follow prompt more strictly
            num_inference_steps=40,
        ).images[0]
    else:
        print("Warning: current pipeline does not support mask-based inpainting; running img2img instead.")
        result = pipe_inpaint(
            prompt=prompt,
            negative_prompt=negative_prompt,
            image=base_for_pipe,
            strength=0.9,
            guidance_scale=9.0,
            num_inference_steps=40,
        ).images[0]

    # Resize back if needed (after multiple-of-8 adjustment)
    if result.size != (padded_w, padded_h):
        result = result.resize((padded_w, padded_h), Image.LANCZOS)

    # ---- 3. Optional cleanup: snap bright background to pure white ----
    arr = np.array(result)
    avg = arr.mean(axis=2)
    bg_mask = avg > 240  # high brightness = likely background
    arr[bg_mask] = [255, 255, 255]
    result_clean = Image.fromarray(arr)

    # NOTE: we now RETURN the padded result (with margins), NOT cropped.
    return result_clean, mask


if __name__ == "__main__":
    img = Image.open("input/sofa_segmentation.png")  # broken sofa image

    prompt = (
        "A single modern light gray fabric sofa, centered in the image, fully "
        "visible from top to bottom with smooth continuous upholstery matching "
        "the existing fragments. The sofa is surrounded on all sides by a pure "
        "white background with clear white margins; no part of the sofa touches "
        "or is cut off by the image edges. No blankets, pillows, decorations, "
        "or other objects."
    )

    out, generated_mask = inpaint_from_image_and_prompt(img, prompt)
    out.save(OUTPUT_DIR / "sofa_inpainted.png")
    generated_mask.save(OUTPUT_DIR / "generated_mask.png")



