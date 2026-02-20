import gc
import os
import sys
import argparse
import asyncio
import tempfile
from io import BytesIO
from time import time
from PIL import Image
from collections.abc import AsyncIterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager

import torch
import uvicorn
import psutil
from loguru import logger
from fastapi import FastAPI, UploadFile, File, APIRouter, Form
from fastapi.responses import Response, StreamingResponse
from starlette.datastructures import State

from config import settings
from modules.image_edit import QwenEditModule
from modules.rembg_birefnet import BiRefNetPreprocess
from utils_glb import normalize_glb_to_unit_cube


def _hunyuan_paint_dir():
    return os.path.join(os.path.dirname(__file__), "modules", "hunyuan", "paint")


def _hunyuan_save_dir():
    if getattr(settings, "hunyuan_save_dir", "") and str(settings.hunyuan_save_dir).strip():
        return os.path.abspath(str(settings.hunyuan_save_dir))
    return os.path.join(os.path.dirname(__file__), "hunyuan_cache")


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=10006)
    return parser.parse_args()


def clean_vram() -> None:
    gc.collect()
    torch.cuda.empty_cache()


executor = ThreadPoolExecutor(max_workers=1)


class MyFastAPI(FastAPI):
    state: State
    router: APIRouter
    version: str


@asynccontextmanager
async def lifespan(app: MyFastAPI) -> AsyncIterator[None]:
    sys.stdout.flush()
    sys.stderr.flush()
    mem = psutil.virtual_memory()
    logger.info(f"STARTUP: Memory available: {mem.available / 1024**3:.1f}GB / {mem.total / 1024**3:.1f}GB")
    sys.stdout.flush()
    try:
        from modules.hunyuan.paint.utils.torchvision_fix import apply_fix
        apply_fix()
    except Exception:
        pass

    try:
        logger.info("Loading Hunyuan3D-Omni shape pipeline...")
        sys.stdout.flush()
        torch.cuda.empty_cache()
        gc.collect()
        mem = psutil.virtual_memory()
        logger.info(f"Before checkpoint load: {mem.available / 1024**3:.1f}GB free")
        sys.stdout.flush()
        base = os.path.dirname(os.path.abspath(__file__))
        omni_root = (getattr(settings, "hunyuan_omni_root", "") or "").strip()
        if not omni_root:
            omni_root = os.path.join(base, "Hunyuan3D-Omni")
        omni_root = os.path.abspath(omni_root)
        hy3dshape_dir = os.path.join(omni_root, "hy3dshape")
        if not os.path.isdir(hy3dshape_dir):
            raise SystemExit(
                f"Hunyuan3D-Omni not found at {omni_root}. Copy the full repo into this app folder:\n"
                "  git clone https://github.com/Tencent-Hunyuan/Hunyuan3D-Omni.git Hunyuan3D-Omni\n"
                "so that Hunyuan3D-Omni/hy3dshape exists inside this directory. All paths are relative to this app."
            )
        if omni_root not in sys.path:
            sys.path.insert(0, omni_root)
            logger.info(f"Hunyuan3D-Omni root on path: {omni_root}")
        from hy3dshape.pipelines import Hunyuan3DOmniSiTFlowMatchingPipeline
        device = f"cuda:{settings.hunyuan_gpu}" if torch.cuda.is_available() else "cpu"
        variant = "ema" if getattr(settings, "hunyuan_omni_use_ema", False) else None
        app.state.hunyuan_shape = Hunyuan3DOmniSiTFlowMatchingPipeline.from_pretrained(
            getattr(settings, "hunyuan_omni_repo_id", "tencent/Hunyuan3D-Omni"),
            variant=variant,
            device=device,
            dtype=torch.float16,
        )
        mem = psutil.virtual_memory()
        logger.info(f"After checkpoint load: {mem.available / 1024**3:.1f}GB free")
        sys.stdout.flush()
        logger.info("Hunyuan3D-Omni shape pipeline loaded")
    except Exception as e:
        logger.exception(f"Hunyuan3D-Omni shape loading: {e}")
        raise SystemExit("Hunyuan3D-Omni shape failed to load")

    try:
        logger.info("Loading BiRefNet (rembg, same as before)...")
        torch.cuda.empty_cache()
        gc.collect()
        device = f"cuda:{settings.hunyuan_gpu}" if torch.cuda.is_available() else "cpu"
        app.state.birefnet_preprocess = BiRefNetPreprocess(device=device)
        if torch.cuda.is_available():
            app.state.birefnet_preprocess.model
        logger.info("BiRefNet loaded")
    except Exception as e:
        logger.exception(f"BiRefNet loading: {e}")
        raise SystemExit("BiRefNet failed to load")

    try:
        logger.info("Loading Hunyuan3D paint pipeline...")
        torch.cuda.empty_cache()
        gc.collect()
        from modules.hunyuan.paint.textureGenPipeline import Hunyuan3DPaintPipeline, Hunyuan3DPaintConfig
        paint_dir = _hunyuan_paint_dir()
        max_num_view = 6
        resolution = 512
        conf = Hunyuan3DPaintConfig(max_num_view, resolution)
        realesrgan_path = os.path.join(paint_dir, "ckpt", "RealESRGAN_x4plus.pth")
        if not os.path.exists(realesrgan_path):
            fallback = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "Hunyuan3D-2.1", "hy3dpaint", "ckpt", "RealESRGAN_x4plus.pth"))
            realesrgan_path = fallback if os.path.exists(fallback) else realesrgan_path
        conf.realesrgan_ckpt_path = realesrgan_path
        conf.multiview_cfg_path = os.path.join(paint_dir, "cfgs", "hunyuan-paint-pbr.yaml")
        conf.custom_pipeline = os.path.join(paint_dir, "hunyuanpaintpbr")
        conf.bake_exp = getattr(settings, "hunyuan_paint_bake_exp", 4)
        ref_bg = getattr(settings, "hunyuan_paint_reference_bg", "255,255,255")
        try:
            conf.reference_bg_color = tuple(int(x.strip()) for x in ref_bg.split(","))[:3]
        except (ValueError, AttributeError):
            conf.reference_bg_color = (255, 255, 255)
        conf.texture_desaturate = getattr(settings, "hunyuan_paint_texture_desaturate", 0.0)
        conf.texture_gamma = getattr(settings, "hunyuan_paint_texture_gamma", 1.0)
        app.state.hunyuan_paint = Hunyuan3DPaintPipeline(conf)
        logger.info("Hunyuan paint pipeline loaded")
    except Exception as e:
        logger.exception(f"Hunyuan paint loading: {e}")
        raise SystemExit("Hunyuan paint failed to load")

    app.state.ultrashape_refine_available = False
    if getattr(settings, "ultrashape_enable", False) and getattr(settings, "ultrashape_ckpt", "").strip():
        try:
            from modules.ultrashape_refine import load_ultrashape_pipeline
            ckpt = (getattr(settings, "ultrashape_ckpt", "") or "").strip()
            config = (getattr(settings, "ultrashape_config", "") or "").strip()
            if not config:
                config = os.path.join(os.path.dirname(__file__), "..", "UltraShape-1.0", "configs", "infer_dit_refine.yaml")
            device = f"cuda:{settings.hunyuan_gpu}" if torch.cuda.is_available() else "cpu"
            low_vram = getattr(settings, "ultrashape_low_vram", False)
            cache_dir = (getattr(settings, "ultrashape_cache_dir", "") or "").strip()
            if load_ultrashape_pipeline(config_path=config, ckpt_path=ckpt, device=device, low_vram=low_vram, cache_dir=cache_dir):
                app.state.ultrashape_refine_available = True
                logger.info("UltraShape refinement enabled")
        except Exception as e:
            logger.warning(f"UltraShape refinement not loaded: {e}")

    # FireRed image edit (FireRed base + Lightning LoRA, 4 steps)
    try:
        logger.info("Loading FireRed image edit model...")
        torch.cuda.empty_cache()
        gc.collect()
        app.state.qwen_edit = QwenEditModule(settings)
        await app.state.qwen_edit.startup()
        torch.cuda.empty_cache()
        gc.collect()
        logger.info("FireRed image edit model loaded")
    except Exception as e:
        logger.exception(f"FireRed image edit model loading: {e}")
        raise SystemExit("FireRed image edit model failed to load")

    save_dir = _hunyuan_save_dir()
    os.makedirs(save_dir, exist_ok=True)
    app.state.hunyuan_save_dir = save_dir

    logger.info("Warming up pipeline...")
    try:
        warmup_image_path = os.path.join(os.path.dirname(__file__), "warmup_image.png")
        if os.path.isfile(warmup_image_path):
            warmup_image = Image.open(warmup_image_path)
            _ = generation_block(warmup_image, seed=42)
        clean_vram()
        logger.info("Warmup complete.")
    except Exception as e:
        logger.warning(f"Warmup failed (non-critical): {e}")
        clean_vram()

    yield

    if app.state.qwen_edit is not None:
        await app.state.qwen_edit.shutdown()


app = MyFastAPI(title="404 Base Miner Service", version="0.0.0")
app.router.lifespan_context = lifespan


def _quick_convert_obj_to_glb(obj_path: str, glb_path: str) -> None:
    from modules.hunyuan.paint.convert_utils import create_glb_with_pbr_materials
    base = obj_path.replace(".obj", "")
    textures = {}
    if os.path.isfile(base + ".jpg"):
        textures["albedo"] = base + ".jpg"
    elif os.path.isfile(base + ".png"):
        textures["albedo"] = base + ".png"
    else:
        textures["albedo"] = base + ".jpg"
    if os.path.isfile(base + "_metallic.jpg"):
        textures["metallic"] = base + "_metallic.jpg"
    if os.path.isfile(base + "_roughness.jpg"):
        textures["roughness"] = base + "_roughness.jpg"
    create_glb_with_pbr_materials(obj_path, textures, glb_path)


def generation_block(prompt_image: Image.Image, seed: int = -1):
    t_start = time()

    # Step 1: Edit image with FireRed (clean 3/4 view, neutral bg)
    edit_prompt = (
        "Show this object in three-quarters view and make sure it is fully visible. "
        "Turn background neutral solid color contrasting with an object. "
        "Delete background details. Delete watermarks. "
        "Keep object colors. Sharpen image details"
    )
    if app.state.qwen_edit is not None:
        clean_vram()
        logger.info("Editing image with FireRed...")
        prompt_image = app.state.qwen_edit.edit_image(
            prompt_image=prompt_image,
            seed=seed if seed >= 0 else 42,
            prompt=edit_prompt,
        )
        t_edit = time()
        logger.debug(f"FireRed image editing took: {t_edit - t_start:.2f}s")

    # Step 2: Rembg (BiRefNet) + crop
    logger.info("Rembg (BiRefNet) + crop...")
    rgba_image = app.state.birefnet_preprocess(prompt_image)

    logger.info("Hunyuan3D-Omni shape generation...")
    seed_use = seed if seed >= 0 else 42
    pipeline = app.state.hunyuan_shape
    device = getattr(pipeline, "device", torch.device("cuda"))
    if seed_use >= 0:
        gen = torch.Generator(device=device).manual_seed(seed_use)
    else:
        gen = None
    shape_steps = getattr(settings, "hunyuan_shape_steps", 50)
    shape_octree = getattr(settings, "hunyuan_shape_octree", 512)
    shape_chunks = getattr(settings, "hunyuan_shape_chunks", 8000)
    dtype = getattr(pipeline, "dtype", torch.float16)
    bbox = torch.tensor([[[1.0, 1.0, 1.0]]], device=device, dtype=dtype)
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
        rgba_image.save(f.name, "PNG")
        try:
            result = pipeline(
                image=f.name,
                bbox=bbox,
                num_inference_steps=shape_steps,
                guidance_scale=4.5,
                generator=gen,
                box_v=1.01,
                octree_resolution=shape_octree,
                mc_level=0.0,
                num_chunks=shape_chunks,
                mc_mode="mc",
                output_type="trimesh",
                fast_decode=getattr(settings, "hunyuan_omni_flashvdm", False),
            )
            mesh = result["shapes"][0][0]
            try:
                from hy3dshape.postprocessors import FloaterRemover, DegenerateFaceRemover
                mesh = FloaterRemover()(mesh)
                mesh = DegenerateFaceRemover()(mesh)
            except Exception:
                pass
        finally:
            try:
                os.unlink(f.name)
            except Exception:
                pass

    save_dir = app.state.hunyuan_save_dir
    initial_glb = os.path.join(save_dir, "current_initial.glb")
    obj_path = os.path.join(save_dir, "current_texturing.obj")
    textured_glb = os.path.join(save_dir, "current_textured.glb")

    mesh.export(initial_glb)
    mesh_path_for_paint = initial_glb
    refined_glb = os.path.join(save_dir, "current_refined.glb")
    if getattr(app.state, "ultrashape_refine_available", False):
        from modules.ultrashape_refine import refine_mesh
        device = f"cuda:{settings.hunyuan_gpu}" if torch.cuda.is_available() else "cpu"
        out = refine_mesh(
            image_rgba=rgba_image,
            coarse_glb_path=initial_glb,
            output_glb_path=refined_glb,
            device=device,
            seed=seed_use,
            num_latents=getattr(settings, "ultrashape_num_latents", 32768),
            steps=getattr(settings, "ultrashape_steps", 50),
            chunk_size=getattr(settings, "ultrashape_chunk_size", 8000),
            octree_res=getattr(settings, "ultrashape_octree_res", 1024),
        )
        if out and os.path.isfile(out):
            mesh_path_for_paint = out
            logger.info("Using UltraShape refined mesh for texturing")

    final_glb_path = initial_glb
    cwd_before = os.getcwd()
    try:
        os.chdir(save_dir)
        try:
            textured_output = app.state.hunyuan_paint(
                mesh_path=mesh_path_for_paint,
                image_path=rgba_image,
                output_mesh_path=obj_path,
                use_remesh=True,
                save_glb=True,
            )
            if textured_output and textured_output.endswith('.glb') and os.path.exists(textured_output):
                final_glb_path = textured_output
            else:
                # Fallback to manual conversion if pipeline didn't return GLB
                _quick_convert_obj_to_glb(obj_path, textured_glb)
                final_glb_path = textured_glb
        except Exception as e:
            logger.warning(f"Texture generation failed, using untextured mesh: {e}")
            final_glb_path = initial_glb
    finally:
        os.chdir(cwd_before)
    buffer = BytesIO()
    normalize_glb_to_unit_cube(final_glb_path, buffer)
    buffer.seek(0)

    logger.debug(f"Total generation took: {time() - t_start:.2f}s")
    clean_vram()
    return buffer


@app.post("/generate")
async def generate_model(prompt_image_file: UploadFile = File(...), seed: int = Form(-1)) -> Response:
    logger.info("Task received. Prompt-Image")
    contents = await prompt_image_file.read()
    prompt_image = Image.open(BytesIO(contents))

    loop = asyncio.get_running_loop()
    buffer = await loop.run_in_executor(executor, generation_block, prompt_image, seed)
    buffer_size = len(buffer.getvalue())
    buffer.seek(0)
    logger.info("Task completed.")

    async def generate_chunks():
        chunk_size = 1024 * 1024
        while chunk := buffer.read(chunk_size):
            yield chunk

    return StreamingResponse(
        generate_chunks(),
        media_type="application/octet-stream",
        headers={"Content-Length": str(buffer_size)},
    )


@app.get("/version", response_model=str)
async def version() -> str:
    return app.version


@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "healthy"}


if __name__ == "__main__":
    args = get_args()
    uvicorn.run(app, host=args.host, port=args.port, reload=False)
