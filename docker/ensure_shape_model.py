#!/usr/bin/env python3
"""Download Hunyuan shape model from HF if not present (so entrypoint can convert ckpt->safetensors before serve)."""
import os
import sys

base_dir = os.environ.get("HY3DGEN_MODELS", "/app/cache")
model_path = os.environ.get("HUNYUAN_MODEL_PATH", "tencent/Hunyuan3D-2.1")
subfolder = os.environ.get("HUNYUAN_SUBFOLDER", "hunyuan3d-dit-v2-1")
model_fld = os.path.join(base_dir, model_path)
model_dir = os.path.join(model_fld, subfolder)
config_path = os.path.join(model_dir, "config.yaml")

if os.path.isfile(config_path):
    print(f"[ensure_shape_model] Model dir already present: {model_dir}")
    sys.exit(0)

print(f"[ensure_shape_model] Downloading shape model to {model_fld}...")
os.makedirs(model_fld, exist_ok=True)
try:
    from huggingface_hub import snapshot_download
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    path = snapshot_download(
        repo_id=model_path,
        revision=os.environ.get("HUNYUAN_HF_REVISION", "main"),
        allow_patterns=[f"{subfolder}/*"],
        local_dir=model_fld,
        token=token or None,
    )
    model_dir = os.path.join(path, subfolder) if os.path.isdir(os.path.join(path, subfolder)) else path
    print(f"[ensure_shape_model] Download done.")
except Exception as e:
    print(f"[ensure_shape_model] Download failed: {e}")
    print("[ensure_shape_model] If deployment has no outbound HTTPS to huggingface.co, build the image with the model baked in (see Dockerfile pre-download step).")
    sys.exit(1)
