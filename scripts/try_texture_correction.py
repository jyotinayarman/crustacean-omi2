#!/usr/bin/env python3
"""Apply texture desaturation + gamma to an image and save for comparison."""
import argparse
import os
import sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def load_image_as_tensor(path: str, device: str = "cpu") -> torch.Tensor:
    img = Image.open(path).convert("RGB")
    arr = np.array(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).to(device)

def apply_correction(rgb: torch.Tensor, desaturate: float = 0.0, gamma: float = 1.0) -> torch.Tensor:
    if desaturate > 0:
        gray = rgb.mean(dim=-1, keepdim=True)
        rgb = (1 - desaturate) * rgb + desaturate * gray
    if gamma != 1.0:
        rgb = torch.pow(rgb.clamp(min=1e-6), 1.0 / gamma)
    return rgb.clamp(0.0, 1.0)

def tensor_to_pil(t: torch.Tensor) -> Image.Image:
    arr = (t.cpu().numpy() * 255).astype(np.uint8)
    return Image.fromarray(arr)


def main():
    p = argparse.ArgumentParser(description="Apply desaturation + gamma to an image.")
    p.add_argument("image", default="/home/user/bittensor/leader_png_r5/7fa9bef3-2308-4613-9afb-c3dd2c94d9ef.png", nargs="?")
    p.add_argument("--out", "-o", default=None, help="Output path (default: same dir as image, with _corrected suffix)")
    p.add_argument("--desaturate", "-s", type=float, default=0.2)
    p.add_argument("--gamma", "-g", type=float, default=1.15)
    p.add_argument("--side-by-side", action="store_true", help="Save original | corrected in one image")
    args = p.parse_args()

    path = os.path.abspath(args.image)
    if not os.path.isfile(path):
        print(f"Not a file: {path}")
        return 1

    device = "cuda" if torch.cuda.is_available() else "cpu"
    rgb = load_image_as_tensor(path, device)
    corrected = apply_correction(rgb.clone(), desaturate=args.desaturate, gamma=args.gamma)

    out_path = args.out
    if out_path is None:
        base, ext = os.path.splitext(path)
        out_path = f"{base}_corrected_s{args.desaturate}_g{args.gamma}{ext}"
    out_path = os.path.abspath(out_path)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

    if args.side_by_side:
        w, h = rgb.shape[1], rgb.shape[0]
        left = tensor_to_pil(rgb)
        right = tensor_to_pil(corrected)
        combined = Image.new("RGB", (w * 2, h))
        combined.paste(left, (0, 0))
        combined.paste(right, (w, 0))
        combined.save(out_path)
        print(f"Saved side-by-side: {out_path}")
    else:
        tensor_to_pil(corrected).save(out_path)
        print(f"Saved: {out_path}")

    return 0


if __name__ == "__main__":
    exit(main())
