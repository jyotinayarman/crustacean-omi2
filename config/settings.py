from pathlib import Path
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings

config_dir = Path(__file__).parent


class Settings(BaseSettings):
    api_title: str = "404 Base Miner Service"

    # API settings
    host: str = "0.0.0.0"
    port: int = 10006

    # GPU settings
    qwen_gpu: int = Field(default=0, env="QWEN_GPU")
    hunyuan_gpu: int = Field(default=0, env="HUNYUAN_GPU")
    dtype: str = Field(default="bf16", env="QWEN_DTYPE")

    # Hugging Face settings
    hf_token: Optional[str] = Field(default=None, env="HF_TOKEN")

    # Hunyuan3D-Omni shape (image + optional point/voxel/bbox/pose control)
    hunyuan_omni_repo_id: str = Field(default="tencent/Hunyuan3D-Omni", env="HUNYUAN_OMNI_REPO_ID")
    hunyuan_omni_root: str = Field(
        default="",
        env="HUNYUAN_OMNI_ROOT",
        description="Path to cloned Hunyuan3D-Omni repo (for hy3dshape); empty = repo root sibling or cwd",
    )
    hunyuan_omni_use_ema: bool = Field(default=False, env="HUNYUAN_OMNI_USE_EMA")
    hunyuan_omni_flashvdm: bool = Field(default=False, env="HUNYUAN_OMNI_FLASHVDM")
    hunyuan_save_dir: str = Field(default="", env="HUNYUAN_SAVE_DIR")
    hunyuan_paint_bake_exp: int = Field(default=4, env="HUNYUAN_PAINT_BAKE_EXP")
    hunyuan_paint_reference_bg: str = Field(default="255,255,255", env="HUNYUAN_PAINT_REFERENCE_BG")
    hunyuan_paint_texture_desaturate: float = Field(default=0.25, env="HUNYUAN_PAINT_TEXTURE_DESATURATE")
    hunyuan_paint_texture_gamma: float = Field(default=1.15, env="HUNYUAN_PAINT_TEXTURE_GAMMA")
    hunyuan_shape_steps: int = Field(default=50, env="HUNYUAN_SHAPE_STEPS")
    hunyuan_shape_octree: int = Field(default=384, env="HUNYUAN_SHAPE_OCTREE")
    hunyuan_shape_chunks: int = Field(default=8000, env="HUNYUAN_SHAPE_CHUNKS")

    ultrashape_enable: bool = Field(default=True, env="ULTRASHAPE_ENABLE")
    ultrashape_ckpt: str = Field(
        default="infinith/UltraShape",
        env="ULTRASHAPE_CKPT",
        description="Path to ultrashape_v1.pt, or 'infinith/UltraShape' to download from Hugging Face",
    )
    ultrashape_cache_dir: str = Field(
        default="",
        env="ULTRASHAPE_CACHE_DIR",
        description="Directory to cache HF-downloaded checkpoint; empty = HF default cache",
    )
    ultrashape_config: str = Field(default="", env="ULTRASHAPE_CONFIG")
    ultrashape_num_latents: int = Field(default=16384, env="ULTRASHAPE_NUM_LATENTS")
    ultrashape_steps: int = Field(default=15, env="ULTRASHAPE_STEPS")
    ultrashape_chunk_size: int = Field(default=6000, env="ULTRASHAPE_CHUNK_SIZE")
    ultrashape_octree_res: int = Field(default=384, env="ULTRASHAPE_OCTREE_RES")
    ultrashape_low_vram: bool = Field(default=False, env="ULTRASHAPE_LOW_VRAM")

    # Image Edit settings (FireRed base + Lightning LoRA)
    qwen_edit_base_model_path: str = Field(
        default="Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors",
        env="QWEN_EDIT_BASE_MODEL_PATH"
    )
    qwen_edit_model_path: str = Field(
        default="FireRedTeam/FireRed-Image-Edit-1.0",
        env="QWEN_EDIT_MODEL_PATH"
    )
    qwen_edit_lora_repo: str = Field(
        default="lightx2v/Qwen-Image-Edit-2511-Lightning",
        env="QWEN_EDIT_LORA_REPO"
    )
    qwen_edit_height: int = Field(default=1024, env="QWEN_EDIT_HEIGHT")
    qwen_edit_width: int = Field(default=1024, env="QWEN_EDIT_WIDTH")
    qwen_edit_low_vram: bool = Field(
        default=False,
        env="QWEN_EDIT_LOW_VRAM",
        description="If true, run edit at 768×768 to lower VRAM peak (e.g. when 80GB OOMs at edit)",
    )
    num_inference_steps: int = Field(default=4, env="NUM_INFERENCE_STEPS")
    true_cfg_scale: float = Field(default=1.0, env="TRUE_CFG_SCALE")
    qwen_edit_prompt_path: Path = Field(
        default=config_dir.joinpath("qwen_edit_prompt.json"),
        env="QWEN_EDIT_PROMPT_PATH"
    )

    # Multi-view generation prompts
    left_view_prompt: str = Field(
        default="Show this object in left three-quarters view and make sure it is fully visible. Turn background neutral solid color contrasting with an object. Delete background details. Delete watermarks. Keep object colors. Sharpen image details",
        env="LEFT_VIEW_PROMPT"
    )
    right_view_prompt: str = Field(
        default="Show this object in right three-quarters view and make sure it is fully visible. Turn background neutral solid color contrasting with an object. Delete background details. Delete watermarks. Keep object colors. Sharpen image details",
        env="RIGHT_VIEW_PROMPT"
    )
    back_view_prompt: str = Field(
        default="Show this object from the back view and make sure it is fully visible. Turn background neutral solid color contrasting with an object. Delete background details. Delete watermarks. Keep object colors. Sharpen image details",
        env="BACK_VIEW_PROMPT"
    )

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = Settings()

__all__ = ["Settings", "settings"]
