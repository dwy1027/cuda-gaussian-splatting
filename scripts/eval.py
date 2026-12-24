#!/usr/bin/env python3
"""Evaluate PSNR/SSIM/FPS for a trained PLY on a dataset split."""

from __future__ import annotations

import argparse
import json
import time

import torch

from gaussian_splatting.camera import resize_camera
from gaussian_splatting.dataset_colmap import load_colmap_scene
from gaussian_splatting.dataset_nerf import load_nerf_synthetic
from gaussian_splatting.metrics import lpips_score, psnr, ssim
from gaussian_splatting.offline_render import load_model_from_ply
from gaussian_splatting.procedural import build_procedural_scene
from gaussian_splatting.render_api import render
from gaussian_splatting.trainer import _to_chw


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ply", required=True)
    p.add_argument("--source", choices=["procedural", "nerf", "colmap"], default="procedural")
    p.add_argument("--data", default="")
    p.add_argument("--width", type=int, default=48)
    p.add_argument("--height", type=int, default=48)
    p.add_argument("--device", default="cpu")
    p.add_argument("--lpips", action="store_true")
    p.add_argument("--max-side", type=int, default=0)
    args = p.parse_args()

    if args.source == "procedural":
        _, cams, _, _ = build_procedural_scene(args.width, args.height)
        bg = 0.0
    elif args.source == "nerf":
        cams = load_nerf_synthetic(args.data, "test", white_background=True)
        cams = [resize_camera(c, args.width, args.height) for c in cams]
        bg = 1.0
    else:
        all_cams, _, _ = load_colmap_scene(args.data)
        held = [c for i, c in enumerate(all_cams) if i % 8 == 0]
        if args.max_side > 0:
            cams = []
            for c in held:
                scale = args.max_side / max(c.width, c.height)
                cams.append(resize_camera(c, max(1, int(round(c.width * scale))), max(1, int(round(c.height * scale)))))
        else:
            cams = [resize_camera(c, args.width, args.height) for c in held]
        bg = 0.0

    model = load_model_from_ply(args.ply, device=args.device)
    device = model.means.device
    bg_t = torch.full((3,), bg, device=device)
    psnrs, ssims, lpips_vals = [], [], []
    t0 = time.perf_counter()
    with torch.no_grad():
        for cam in cams:
            pred = render(model, cam.to_torch(device), bg=bg_t).image.clamp(0, 1)
            gt = _to_chw(cam.image, device)
            psnrs.append(psnr(pred, gt))
            ssims.append(ssim(pred, gt))
            if args.lpips:
                val = lpips_score(pred, gt)
                if val is not None:
                    lpips_vals.append(val)
    elapsed = time.perf_counter() - t0
    out = {
        "psnr": sum(psnrs) / len(psnrs),
        "ssim": sum(ssims) / len(ssims),
        "fps": len(cams) / elapsed if elapsed > 0 else 0.0,
        "n_views": len(cams),
        "seconds": elapsed,
    }
    if lpips_vals:
        out["lpips"] = sum(lpips_vals) / len(lpips_vals)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
