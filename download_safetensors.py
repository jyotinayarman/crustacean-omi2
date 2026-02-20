"""
Try to download safetensors version from HuggingFace, or provide conversion instructions.
Run on a machine with sufficient RAM (16GB+ recommended).

Usage: conda run -n diffsplat python download_safetensors.py
"""
import os
import sys

def try_download_safetensors():
    """Try to download safetensors version from HuggingFace."""
    try:
        from huggingface_hub import snapshot_download, hf_hub_download
        repo_id = "tencent/Hunyuan3D-2.1"
        subfolder = "hunyuan3d-dit-v2-1"
        
        base_dir = os.environ.get('HY3DGEN_MODELS', '~/.cache/hy3dgen')
        model_fld = os.path.expanduser(os.path.join(base_dir, repo_id))
        model_path = os.path.expanduser(os.path.join(base_dir, repo_id, subfolder))
        
        safetensors_file = os.path.join(model_path, "model.fp16.safetensors")
        
        if os.path.exists(safetensors_file):
            print(f"Safetensors file already exists: {safetensors_file}")
            return True
        
        print(f"Checking HuggingFace for safetensors version...")
        try:
            # Try to download just the safetensors file
            downloaded = hf_hub_download(
                repo_id=repo_id,
                filename=f"{subfolder}/model.fp16.safetensors",
                local_dir=model_fld,
                local_dir_use_symlinks=False
            )
            print(f"Downloaded safetensors: {downloaded}")
            return True
        except Exception as e:
            print(f"Safetensors not available on HuggingFace: {e}")
            print("\nSafetensors version not found. You need to convert locally.")
            print("\nTo convert, run on a machine with 16GB+ RAM:")
            print("  conda run -n diffsplat python convert_ckpt_to_safetensors.py")
            return False
            
    except ImportError:
        print("huggingface_hub not installed. Install with: pip install huggingface_hub")
        return False
    except Exception as e:
        print(f"Error: {e}")
        return False

if __name__ == "__main__":
    success = try_download_safetensors()
    sys.exit(0 if success else 1)
