# Qwen Offline Test Harness Setup

Follow the steps below to provision everything the offline `QwenVLClient` needs so that `test_qwen_client.py` can run end-to-end.

## 1. Create/activate a Python environment

```bash
cd /home/guest/CAST_Project/CAST_pipeline
python -m venv .venv
source .venv/bin/activate
```

(Use your preferred environment manager if you already have one.)

## 2. Install dependencies for the Qwen client

```bash
pip install --upgrade pip
pip install -r thirdparty/Qwen/requirements.txt
```

The updated requirements file now pins a recent `transformers` build (for `SiglipImageProcessor`), adds `diffusers`, and pulls in helper libraries like `einops` and `huggingface_hub`.

## 3. Download the Qwen3-VL-4B-Instruct checkpoint locally

`QwenVLClient` now defaults to `Qwen/Qwen3-VL-4B-Instruct`, the newer 4B instruction-tuned model that still produces structured JSON output and reasoning-guided captions while using significantly less GPU memory than the 7B release. It uses the `Qwen3VLForConditionalGeneration`/`AutoProcessor` pair that appears in the Hugging Face quickstart.

Download the model once and point the client at the unpacked folder:

```bash
mkdir -p models/qwen
huggingface-cli download Qwen/Qwen3-VL-4B-Instruct \
  --local-dir models/qwen/Qwen3-VL-4B-Instruct \
  --local-dir-use-symlinks False
export QWEN_LOCAL_MODEL="$PWD/models/qwen/Qwen3-VL-4B-Instruct"
```

Tips:
- Run `huggingface-cli login` first if the checkpoint requires authentication.
- Keep the unpacked folder on a fast SSD; the checkpoint is smaller than the 7B release but still benefits from SSD speeds.
- Set `QWEN_DEVICE=cpu` if you do not have GPU access (runs will be slow) or `QWEN_DTYPE=float16`/`bfloat16` for GPU efficiency.
- Need the 7B behavior again? Download `Qwen/Qwen2.5-VL-7B-Instruct` into `models/qwen/Qwen2.5-VL-7B-Instruct` and override `QWEN_LOCAL_MODEL` to that path.

## 4. Pre-fetch the Stable Diffusion Inpainting weights

`thirdparty/Diffuser/inpaint.py` calls `StableDiffusionInpaintPipeline.from_pretrained("runwayml/stable-diffusion-inpainting")`. Pull the repo into the Hugging Face cache so it can be resolved offline:

```bash
mkdir -p models/diffusers-cache
export HF_HOME="$PWD/models/diffusers-cache"
export HF_HUB_OFFLINE=1  # prevents accidental network calls once cached
huggingface-cli download runwayml/stable-diffusion-inpainting \
  --local-dir "$HF_HOME/models--runwayml--stable-diffusion-inpainting" \
  --local-dir-use-symlinks False
```

As a fallback, also cache `runwayml/stable-diffusion-v1-5` (used when explicit mask support fails):

```bash
huggingface-cli download runwayml/stable-diffusion-v1-5 \
  --local-dir "$HF_HOME/models--runwayml--stable-diffusion-v1-5" \
  --local-dir-use-symlinks False
```

With `HF_HOME` pointed at the cache directory and `HF_HUB_OFFLINE=1`, Diffusers will load the local snapshots without touching the network.

## 5. Prepare input/output folders

Ensure at least one PNG lives under `thirdparty/Qwen/input/` (or rename one from `thirdparty/Qwen/inputs/`). The script writes artifacts to `thirdparty/Qwen/output/` automatically.

## 6. Run the smoke test

```bash
cd thirdparty/Qwen
python test_qwen_client.py
```

You should see sectioned logs for each client method. When the inpainting step succeeds, inspect `thirdparty/Qwen/output/edited.png` and the JSON summary printed at the bottom.

## Troubleshooting

- **Model load failure**: verify `QWEN_LOCAL_MODEL` points to the folder containing `config.json` and `model.safetensors` files, and that the environment can see enough VRAM (set `QWEN_DTYPE=float16` or `bfloat16` for GPU, `float32` for CPU).
- **Diffuser import errors**: confirm `diffusers>=0.27.0` and `transformers>=4.43.0` are installed, then delete any stale wheels from the environment before re-installing.
- **Cache misses offline**: double-check `HF_HOME` contains the downloaded repos and keep `HF_HUB_OFFLINE=1` only after downloads finish.
