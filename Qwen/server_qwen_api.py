# server_qwen_api.py
from typing import Any, Dict, List, Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import os, io, base64, re
import torch

from transformers import AutoProcessor, AutoModelForCausalLM, AutoModel

# Prefer explicit *ForConditionalGeneration* heads so we get `.generate`
try:
    from transformers import Qwen2_5_VLForConditionalGeneration as Qwen25VLForCondGen
except Exception:
    Qwen25VLForCondGen = None
try:
    from transformers import Qwen2VLForConditionalGeneration as Qwen2VLForCondGen
except Exception:
    Qwen2VLForCondGen = None
try:
    from transformers import Qwen3VLForConditionalGeneration as Qwen3VLForCondGen
except Exception:
    Qwen3VLForCondGen = None

app = FastAPI(title="Qwen VL Local API")

class ChatRequest(BaseModel):
    messages: List[Dict[str, Any]]
    max_new_tokens: Optional[int] = 128

# Globals
model = None
processor = None
load_error: Optional[str] = None

# Accept data URLs besides paths/URLs
_DATA_URL_RE = re.compile(r"^data:image/[^;]+;base64,(?P<b64>[A-Za-z0-9+/=\n\r]+)$")
def _maybe_decode_data_url(s: str):
    m = _DATA_URL_RE.match(s.strip()) if isinstance(s, str) else None
    if not m:
        return s
    try:
        from PIL import Image
        raw = base64.b64decode(m.group("b64"))
        return Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception:
        return s

def _normalize_messages(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Convert any data-URL image strings to PIL; keep file paths/HTTP URLs as strings."""
    out = []
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content", m.get("text", ""))
        if isinstance(content, list):
            newc = []
            for part in content:
                if isinstance(part, dict) and part.get("type") == "image":
                    imgref = _maybe_decode_data_url(part.get("image"))
                    newc.append({"type": "image", "image": imgref})
                else:
                    newc.append(part)
            out.append({"role": role, "content": newc})
        else:
            out.append({"role": role, "content": content})
    return out

def _load_qwen_model(model_name: str):
    """
    Prefer a *ForConditionalGeneration* class (has .generate),
    then AutoModelForCausalLM, and only last resort AutoModel (no .generate).
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype  = torch.bfloat16 if torch.cuda.is_available() else torch.float32

    proc = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)

    # 1) Explicit CG heads by family/name
    lname = model_name.lower()
    try_classes = []
    if ("qwen2.5-vl" in lname) or ("qwen2_5-vl" in lname) or ("qwen2.5/vl" in lname):
        if Qwen25VLForCondGen is not None:
            try_classes.append(Qwen25VLForCondGen)
    if "qwen2-vl" in lname and Qwen2VLForCondGen is not None:
        try_classes.append(Qwen2VLForCondGen)
    if "qwen3-vl" in lname and Qwen3VLForCondGen is not None:
        try_classes.append(Qwen3VLForCondGen)

    for cls in try_classes:
        try:
            mdl = cls.from_pretrained(
                model_name,
                trust_remote_code=True,
                torch_dtype=dtype,
                device_map="auto" if device == "cuda" else None,
            )
            mdl.eval()
            return mdl, proc
        except Exception:
            pass  # try next

    # 2) Generic causal LM head
    try:
        mdl = AutoModelForCausalLM.from_pretrained(
            model_name,
            trust_remote_code=True,
            torch_dtype=dtype,
            device_map="auto" if device == "cuda" else None,
        )
        mdl.eval()
        return mdl, proc
    except Exception:
        pass

    # 3) LAST resort: base AutoModel (no .generate)
    mdl = AutoModel.from_pretrained(
        model_name,
        trust_remote_code=True,
        torch_dtype=dtype,
        device_map="auto" if device == "cuda" else None,
    )
    mdl.eval()
    return mdl, proc

@app.on_event("startup")
def startup_load_model():
    global model, processor, load_error
    try:
        # Use 7B Instruct by default; it’s lighter and includes the gen head
        model_name = os.environ.get("QWEN_MODEL_NAME", "Qwen/Qwen2.5-VL-7B-Instruct")
        model, processor = _load_qwen_model(model_name)
        load_error = None
    except Exception as e:
        load_error = f"{type(e).__name__}: {e}"

@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": load_error is None and model is not None,
        "error": load_error,
        "class": None if model is None else model.__class__.__name__,
        "has_generate": None if model is None else hasattr(model, "generate"),
        "has_chat": None if model is None else hasattr(model, "chat"),
        "note": (
            None if (model is None or hasattr(model, "generate") or hasattr(model, "chat"))
            else "Loaded a base model (no .generate/.chat). Ensure a *ForConditionalGeneration* class is used."
        ),
    }

@app.post("/chat")
def chat(req: ChatRequest):
    if load_error:
        raise HTTPException(status_code=500, detail={"model_load_error": load_error})
    if model is None or processor is None:
        raise HTTPException(status_code=503, detail="Model not available")

    messages = _normalize_messages(req.messages)
    max_new_tokens = req.max_new_tokens or 128

    # Path A: if the repo exposes .chat(...) use it (some Qwen repos do)
    if hasattr(model, "chat"):
        try:
            gen_cfg = {"max_new_tokens": max_new_tokens}
            out = model.chat(processor, messages, generation_config=gen_cfg)
            texts = out if isinstance(out, list) else [str(out)]
            return {"outputs": texts}
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Generation failed (chat): {e}")

    # Path B: classic generate via chat template
    try:
        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to process messages: {e}")

    try:
        if hasattr(inputs, "to"):
            inputs = inputs.to(model.device)
        else:
            inputs = {k: v.to(model.device) if hasattr(v, "to") else v for k, v in inputs.items()}
    except Exception:
        pass

    if not hasattr(model, "generate"):
        raise HTTPException(status_code=500, detail="Loaded model has no .generate and no .chat")

    try:
        generated = model.generate(**inputs, max_new_tokens=max_new_tokens)
        prompt_len = inputs["input_ids"].shape[1]
        trimmed = [out_ids[prompt_len:] for out_ids in generated]
        texts = processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        return {"outputs": texts}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Generation failed (generate): {e}")
