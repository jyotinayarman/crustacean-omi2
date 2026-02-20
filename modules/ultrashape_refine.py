"""
Optional UltraShape-1.0 refinement: refines coarse mesh using already-rembg image.
Requires UltraShape-1.0 repo (e.g. sibling ../UltraShape-1.0 or ULTRASHAPE_ROOT).
Checkpoint: local path or 'infinith/UltraShape' to download from Hugging Face (~7.4 GB).
"""
import os
import sys
from typing import Optional

from loguru import logger

ULTRASHAPE_HF_REPO = "infinith/UltraShape"
ULTRASHAPE_HF_FILENAME = "ultrashape_v1.pt"


def resolve_ultrashape_ckpt(ckpt_path: str, cache_dir: str = "") -> Optional[str]:
    """
    Resolve checkpoint to a local file path. If ckpt_path is an existing file, return it.
    If it equals infinith/UltraShape or is not a file, download from Hugging Face and return
    the path. cache_dir: where to save (empty = use HF default cache).
    """
    ckpt_path = (ckpt_path or "").strip()
    if not ckpt_path:
        return None
    if os.path.isfile(ckpt_path):
        return ckpt_path
    if ckpt_path.replace("\\", "/") != ULTRASHAPE_HF_REPO and not ckpt_path.endswith("/UltraShape"):
        return None
    try:
        from huggingface_hub import hf_hub_download
        kwargs = {"repo_id": ULTRASHAPE_HF_REPO, "filename": ULTRASHAPE_HF_FILENAME}
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)
            kwargs["local_dir"] = os.path.abspath(cache_dir)
            kwargs["local_dir_use_symlinks"] = False
        path = hf_hub_download(**kwargs)
        if path and os.path.isfile(path):
            logger.info(f"UltraShape checkpoint at {path}")
            return path
        if cache_dir:
            return os.path.join(cache_dir, ULTRASHAPE_HF_FILENAME)
        return path
    except Exception as e:
        logger.warning(f"UltraShape HF download failed: {e}")
        return None


def _find_ultrashape_root() -> Optional[str]:
    root = os.environ.get("ULTRASHAPE_ROOT", "").strip()
    if root and os.path.isdir(root):
        return os.path.abspath(root)
    for base in [os.path.dirname(__file__), os.getcwd()]:
        candidate = os.path.join(base, "..", "UltraShape-1.0")
        if os.path.isdir(candidate):
            return os.path.abspath(candidate)
    return None


def _ensure_ultrashape_on_path() -> bool:
    root = _find_ultrashape_root()
    if not root:
        return False
    if root not in sys.path:
        sys.path.insert(0, root)
    return True


_ultrashape_pipeline = None
_ultrashape_config = None
_ultrashape_loader = None


def load_ultrashape_pipeline(
    config_path: str,
    ckpt_path: str,
    device: str = "cuda",
    low_vram: bool = False,
    cache_dir: str = "",
) -> bool:
    """Load UltraShape refinement pipeline. Returns True on success."""
    global _ultrashape_pipeline, _ultrashape_config, _ultrashape_loader
    if not _ensure_ultrashape_on_path():
        logger.warning("UltraShape-1.0 not found (set ULTRASHAPE_ROOT or clone next to Amodelsubmit_upgrade)")
        return False
    if not os.path.isfile(config_path):
        logger.warning(f"UltraShape config not found: {config_path}")
        return False
    resolved_ckpt = resolve_ultrashape_ckpt(ckpt_path, cache_dir=cache_dir)
    if not resolved_ckpt or not os.path.isfile(resolved_ckpt):
        logger.warning(f"UltraShape checkpoint not found: {ckpt_path}")
        return False
    ckpt_path = resolved_ckpt
    try:
        from omegaconf import OmegaConf

        config = OmegaConf.load(config_path)
        from ultrashape.utils.misc import instantiate_from_config

        vae = instantiate_from_config(config.model.params.vae_config)
        dit = instantiate_from_config(config.model.params.dit_cfg)
        conditioner = instantiate_from_config(config.model.params.conditioner_config)
        scheduler = instantiate_from_config(config.model.params.scheduler_cfg)
        image_processor = instantiate_from_config(config.model.params.image_processor_cfg)

        weights = __import__("torch").load(ckpt_path, map_location="cpu")
        vae.load_state_dict(weights["vae"], strict=True)
        dit.load_state_dict(weights["dit"], strict=True)
        conditioner.load_state_dict(weights["conditioner"], strict=True)

        dev = __import__("torch").device(device)
        vae.eval().to(dev)
        dit.eval().to(dev)
        conditioner.eval().to(dev)
        if hasattr(vae, "enable_flashvdm_decoder"):
            vae.enable_flashvdm_decoder()

        from ultrashape.pipelines import UltraShapePipeline

        _ultrashape_pipeline = UltraShapePipeline(
            vae=vae,
            model=dit,
            scheduler=scheduler,
            conditioner=conditioner,
            image_processor=image_processor,
        )
        _ultrashape_pipeline.to(dev)
        if low_vram:
            _ultrashape_pipeline.enable_model_cpu_offload()

        from ultrashape.surface_loaders import SharpEdgeSurfaceLoader

        _ultrashape_loader = SharpEdgeSurfaceLoader(
            num_sharp_points=204800,
            num_uniform_points=204800,
        )
        _ultrashape_config = config
        logger.info("UltraShape refinement pipeline loaded")
        return True
    except Exception as e:
        msg = str(e)
        if "cubvh" in msg.lower():
            logger.warning(
                f"UltraShape pipeline load failed: {e}. "
                "Install cubvh: pip install git+https://github.com/ashawkey/cubvh --no-build-isolation"
            )
        else:
            logger.warning(f"UltraShape pipeline load failed: {e}")
        _ultrashape_pipeline = None
        _ultrashape_config = None
        _ultrashape_loader = None
        return False


def refine_mesh(
    image_rgba,
    coarse_glb_path: str,
    output_glb_path: str,
    device: str = "cuda",
    seed: int = 42,
    num_latents: int = 32768,
    steps: int = 50,
    chunk_size: int = 8000,
    octree_res: int = 1024,
    scale: float = 0.99,
) -> Optional[str]:
    """
    Refine coarse mesh with UltraShape using the already-rembg image.
    image_rgba: PIL Image (RGBA, already background-removed).
    Returns output_glb_path on success, None on failure or if pipeline not loaded.
    """
    global _ultrashape_pipeline, _ultrashape_config, _ultrashape_loader
    if _ultrashape_pipeline is None or _ultrashape_config is None or _ultrashape_loader is None:
        return None
    import torch

    dev = torch.device(device)
    voxel_res = _ultrashape_config.model.params.vae_config.params.voxel_query_res

    try:
        surface = _ultrashape_loader(coarse_glb_path, normalize_scale=scale).to(dev, dtype=torch.float16)
        pc = surface[:, :, :3]

        from ultrashape.utils import voxelize_from_point

        _, voxel_idx = voxelize_from_point(pc, num_latents, resolution=voxel_res)
        generator = torch.Generator(device=dev).manual_seed(seed)

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            mesh_list, _ = _ultrashape_pipeline(
                image=image_rgba,
                voxel_cond=voxel_idx,
                generator=generator,
                box_v=1.0,
                mc_level=0.0,
                octree_resolution=octree_res,
                num_inference_steps=steps,
                num_chunks=chunk_size,
            )
        mesh = mesh_list[0]
        os.makedirs(os.path.dirname(output_glb_path) or ".", exist_ok=True)
        mesh.export(output_glb_path)
        return output_glb_path
    except Exception as e:
        logger.warning(f"UltraShape refinement failed: {e}")
        return None


def is_available() -> bool:
    """True if UltraShape repo is on path and loadable."""
    return _ensure_ultrashape_on_path()
