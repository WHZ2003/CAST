
#!/usr/bin/env python3
import os
import sys
import glob
import random
import argparse
import base64
from io import BytesIO
from typing import List, Tuple, Optional, Dict, Any
from urllib.parse import urlparse

from PIL import Image, ImageDraw

# Third-party deps
import requests

# Import your client (must be in same dir or PYTHONPATH)
try:
    from api_clients import QwenVLClient
except Exception as e:
    print("Failed to import QwenVLClient from api_clients.py:", e)
    sys.exit(1)


# ------------------------------ Helpers ------------------------------

def ensure_dir(p: str) -> None:
    os.makedirs(p, exist_ok=True)


def is_url(s: str) -> bool:
    try:
        return urlparse(s).scheme in ("http", "https")
    except Exception:
        return False


def img_to_data_url(img: Image.Image, fmt: str = "PNG") -> str:
    buf = BytesIO()
    img.save(buf, format=fmt)
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/{fmt.lower()};base64,{b64}"


def file_to_data_url(path: str) -> str:
    try:
        with open(path, "rb") as f:
            raw = f.read()
        # Guess mimetype by extension
        ext = os.path.splitext(path)[1].lower().lstrip(".") or "png"
        if ext == "jpg":
            ext = "jpeg"
        b64 = base64.b64encode(raw).decode("utf-8")
        return f"data:image/{ext};base64,{b64}"
    except Exception as e:
        print(f"[WARN] Could not read {path}: {e}")
        return path


def random_mask_polygon(w: int, h: int, min_frac: float = 0.15, max_frac: float = 0.35, n_verts: int = 6) -> List[Tuple[int, int]]:
    """Create a random polygon covering ~[min_frac, max_frac] of area (rough)."""
    cx, cy = random.randint(w//5, 4*w//5), random.randint(h//5, 4*h//5)
    radius = int(min(w, h) * random.uniform(min_frac, max_frac))
    pts = []
    for i in range(n_verts):
        ang = random.uniform(0, 6.28318)
        r = radius * random.uniform(0.6, 1.0)
        x = max(0, min(w-1, int(cx + r * 1.0 * (random.random()*0.3+0.85) * float(__import__("math").cos(ang)))))  # noqa
        y = max(0, min(h-1, int(cy + r * 1.0 * (random.random()*0.3+0.85) * float(__import__("math").sin(ang)))))  # noqa
        pts.append((x, y))
    return pts


def apply_random_mask(img: Image.Image, mask_color=(0, 0, 0)) -> Image.Image:
    img = img.convert("RGB")
    w, h = img.size
    poly = random_mask_polygon(w, h)
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    draw.polygon(poly, fill=mask_color + (255,))
    # Composite: overlay opaque polygon onto image
    masked = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
    return masked


def prepare_image_ref(path_or_url: str) -> str:
    if is_url(path_or_url):
        return path_or_url
    return file_to_data_url(path_or_url)


def save_text(path: str, text: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(text if text is not None else "")


def check_local_health(local_url: Optional[str]) -> None:
    if not local_url:
        print("[INFO] No local URL provided; will use remote DashScope if configured.")
        return
    try:
        r = requests.get(local_url.rstrip("/") + "/health", timeout=5)
        if r.ok:
            try:
                info = r.json()
            except Exception:
                info = {}
            print(f"[OK] Local server health: {info}")
        else:
            print(f"[WARN] /health returned {r.status_code}: {r.text[:200]}")
    except Exception as e:
        print(f"[WARN] Could not reach local server {local_url}: {e}")


# ------------------------------ Main ------------------------------

def main(argv: List[str]) -> int:
    parser = argparse.ArgumentParser(description="Mask cats, call local QwenVL, and save outputs.")
    parser.add_argument("--inputs", type=str, default="./inputs", help="Inputs folder with 'cat 1'..'cat 5' images.")
    parser.add_argument("--masked-dir", type=str, default="./masked_inputs", help="Where masked images are saved.")
    parser.add_argument("--out-analyze", type=str, default="./outputs/analyze_image")
    parser.add_argument("--out-filter", type=str, default="./outputs/filter_detections")
    parser.add_argument("--out-edit", type=str, default="./outputs/run_qwen_image_edit")
    parser.add_argument("--local-url", type=str, default=os.environ.get("QWEN_LOCAL_URL", "http://127.0.0.1:8001"))
    parser.add_argument("--api-key", type=str, default=os.environ.get("DASHSCOPE_API_KEY"))
    parser.add_argument("--system", type=str, default="You are a helpful vision-language assistant.")
    parser.add_argument("--user", type=str, default="Describe the scene and list salient objects.")
    args = parser.parse_args(argv)

    # Prepare I/O
    ensure_dir(args.masked_dir)
    ensure_dir(args.out_analyze)
    ensure_dir(args.out_filter)
    ensure_dir(args.out_edit)

    # Find exactly the five files named 'cat 1'..'cat 5' with any extension
    cat_files = []
    for i in range(1, 6):
        # Try common extensions
        found = None
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp"):
            candidates = glob.glob(os.path.join(args.inputs, f"cat{i}.{ext.split('*')[-1]}"))
            if candidates:
                found = candidates[0]
                break
        if not found:
            # Fallback: glob any that startwith "cat {i}"
            alt = sorted(glob.glob(os.path.join(args.inputs, f"cat{i}*")))
            if alt:
                found = alt[0]
        if not found:
            print(f"[WARN] Could not find image for 'cat{i}' in {args.inputs}")
        else:
            cat_files.append((i, found))

    if not cat_files:
        print("[ERROR] No input images found. Expected 'cat1'..'cat5' in ./inputs.")
        return 1

    # Health check
    check_local_health(args.local_url)

    # Client
    client = QwenVLClient(api_key=args.api_key, local_url=args.local_url, timeout=180)

    # Process each cat image
    for idx, path in cat_files:
        try:
            img = Image.open(path).convert("RGB")
        except Exception as e:
            print(f"[WARN] Failed to open {path}: {e}. Skipping.")
            continue

        # 1) Put a random mask and store in masked_inputs
        masked = apply_random_mask(img)
        masked_path = os.path.join(args.masked_dir, f"cat{idx}_masked.png")
        masked.save(masked_path)

        # Prepare refs (data URLs)
        masked_ref = prepare_image_ref(masked_path)
        original_ref = prepare_image_ref(path)

        # 2) Call analyze_image and filter_detections, write outputs
        try:
            text_ai = client.analyze_image(
                image=masked_ref,
                system_prompt=args.system,
                user_prompt=args.user
            )
        except Exception as e:
            text_ai = f"[ERROR] analyze_image failed: {e}"

        out_ai = os.path.join(args.out_analyze, f"cat{idx}_analyze_image.txt")
        save_text(out_ai, text_ai)

        # filter_detections needs original, annotated, and detection_data.
        # We'll pass an empty detection set to let LLM reason.
        det = {"boxes": [], "labels": [], "scores": []}
        try:
            text_fd = client.filter_detections(
                original_image=original_ref,
                annotated_image=masked_ref,
                detection_data=det
            )
        except Exception as e:
            text_fd = f"[ERROR] filter_detections failed: {e}"

        out_fd = os.path.join(args.out_filter, f"cat{idx}_filter_detections.txt")
        save_text(out_fd, text_fd)

        # 3) run_qwen_image_edit: get inpaint prompt (text) and save it.
        try:
            text_edit = client.run_qwen_image_edit(
                image=masked_ref,
                prompt="Given masked regions, propose a concise inpainting instruction to restore occluded content."
            )
        except Exception as e:
            text_edit = f"[ERROR] run_qwen_image_edit failed: {e}"

        out_edit = os.path.join(args.out_edit, f"cat{idx}_run_qwen_image_edit.txt")
        save_text(out_edit, text_edit if isinstance(text_edit, str) else str(text_edit))

        print(f"[OK] Processed cat{idx}:")
        print(f"     masked -> {masked_path}")
        print(f"     analyze_image -> {out_ai}")
        print(f"     filter_detections -> {out_fd}")
        print(f"     run_qwen_image_edit -> {out_edit}")

    print("\nAll done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
