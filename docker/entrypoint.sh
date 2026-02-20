#!/bin/bash
set -e
cd /app

echo "[entrypoint] Starting Amodelsubmit upgrade ultra_slowest..."
export CONVERT_NONINTERACTIVE=1
export PYTHONUNBUFFERED=1
MODEL_DIR="${HY3DGEN_MODELS:-/app/cache}/tencent/Hunyuan3D-2.1/hunyuan3d-dit-v2-1"
CKPT="${MODEL_DIR}/model.fp16.ckpt"
SAFE="${MODEL_DIR}/model.fp16.safetensors"

if [ ! -f "$SAFE" ]; then
  if [ ! -f "$CKPT" ]; then
    echo "[entrypoint] No safetensors or ckpt; downloading shape model from HF..."
    python docker/ensure_shape_model.py || exit 1
  fi
  if [ -f "$CKPT" ]; then
    echo "[entrypoint] Converting model.fp16.ckpt to safetensors (run before serve)..."
    python convert_ckpt_to_safetensors.py || exit 1
    echo "[entrypoint] Conversion done."
  else
    echo "[entrypoint] No ckpt after download; serve will try to download (may use .ckpt and risk OOM)."
  fi
else
  echo "[entrypoint] Using existing safetensors; starting serve."
fi

echo "[entrypoint] Starting serve.py..."
exec python serve.py --host 0.0.0.0 --port 10006 "$@"
