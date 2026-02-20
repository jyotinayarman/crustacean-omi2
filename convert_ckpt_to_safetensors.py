"""
Convert Hunyuan checkpoint from .ckpt (pickle) to .safetensors format.
Safetensors allows partial loading, avoiding OOM when loading 7.45GB checkpoint.

NOTE: This script requires ~16GB RAM to run. If you get OOM, run on a machine with more RAM.

Usage: conda run -n diffsplat python convert_ckpt_to_safetensors.py
"""
import os
import sys
import gc
import torch
from safetensors.torch import save_file

def convert_checkpoint_incremental(ckpt_path, output_path):
    """
    Convert checkpoint incrementally by processing one component at a time.
    This reduces peak memory usage compared to loading everything at once.
    """
    print(f"Loading checkpoint from {ckpt_path}...")
    print("WARNING: This will load the full checkpoint (~7.45GB) into memory.")
    print("Ensure you have at least 16GB RAM available.\n")
    
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=True)
    
    print(f"Checkpoint keys: {list(ckpt.keys())}")
    
    # Process components one at a time and build safetensors dict incrementally
    safetensors_dict = {}
    
    # Process model
    if 'model' in ckpt:
        print(f"\nProcessing model component ({len(ckpt['model'])} parameters)...")
        for key, value in ckpt['model'].items():
            safetensors_dict[f"model.{key}"] = value
        del ckpt['model']
        gc.collect()
        print(f"  Model converted. Current dict size: {len(safetensors_dict)} keys")
    
    # Process vae
    if 'vae' in ckpt:
        print(f"\nProcessing vae component ({len(ckpt['vae'])} parameters)...")
        for key, value in ckpt['vae'].items():
            safetensors_dict[f"vae.{key}"] = value
        del ckpt['vae']
        gc.collect()
        print(f"  VAE converted. Current dict size: {len(safetensors_dict)} keys")
    
    # Process conditioner
    if 'conditioner' in ckpt:
        print(f"\nProcessing conditioner component ({len(ckpt['conditioner'])} parameters)...")
        for key, value in ckpt['conditioner'].items():
            safetensors_dict[f"conditioner.{key}"] = value
        del ckpt['conditioner']
        gc.collect()
        print(f"  Conditioner converted. Current dict size: {len(safetensors_dict)} keys")
    
    del ckpt
    gc.collect()
    
    print(f"\nSaving safetensors to {output_path}...")
    save_file(safetensors_dict, output_path)
    del safetensors_dict
    gc.collect()
    
    # Verify
    if os.path.exists(output_path):
        original_size = os.path.getsize(ckpt_path) / (1024**3)
        new_size = os.path.getsize(output_path) / (1024**3)
        print(f"\n✓ Conversion complete!")
        print(f"  Original size: {original_size:.2f} GB")
        print(f"  New size: {new_size:.2f} GB")
        print(f"\nYou can now use use_safetensors=True in from_pretrained()")
        return True
    else:
        print("ERROR: Output file was not created!")
        return False

def _shape_model_dir():
    """Same path logic as smart_load_model in modules/hunyuan/shape/utils/utils.py."""
    base_dir = os.environ.get("HY3DGEN_MODELS", os.path.expanduser("~/.cache/hy3dgen"))
    model_path = os.environ.get("HUNYUAN_MODEL_PATH", "tencent/Hunyuan3D-2.1")
    subfolder = os.environ.get("HUNYUAN_SUBFOLDER", "hunyuan3d-dit-v2-1")
    return os.path.join(os.path.expanduser(base_dir), model_path, subfolder)


if __name__ == "__main__":
    model_dir = _shape_model_dir()
    ckpt_path = os.path.join(model_dir, "model.fp16.ckpt")
    output_path = os.path.join(model_dir, "model.fp16.safetensors")

    if not os.path.exists(ckpt_path):
        print(f"Error: Checkpoint not found at {ckpt_path}")
        sys.exit(1)
    
    if os.path.exists(output_path):
        response = input(f"{output_path} already exists. Overwrite? (y/n): ")
        if os.environ.get("CONVERT_NONINTERACTIVE", "").lower() in ("1", "true", "yes"):
            print(f"{output_path} already exists, skipping conversion.")
            sys.exit(0)
        if response.lower() != 'y':
            print("Aborted.")
            sys.exit(0)
    
    try:
        success = convert_checkpoint_incremental(ckpt_path, output_path)
        sys.exit(0 if success else 1)
    except RuntimeError as e:
        if "out of memory" in str(e).lower() or "killed" in str(e).lower():
            print("\n" + "="*60)
            print("ERROR: Out of memory during conversion!")
            print("="*60)
            print("\nThis conversion requires ~16GB RAM.")
            print("Options:")
            print("1. Run this script on a machine with more RAM")
            print("2. Add swap space: sudo fallocate -l 8G /swapfile && sudo mkswap /swapfile && sudo swapon /swapfile")
            print("3. Try downloading safetensors from HuggingFace: python download_safetensors.py")
            sys.exit(1)
        raise
