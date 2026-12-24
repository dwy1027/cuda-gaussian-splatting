#!/usr/bin/env python3
"""Offline renderer: stills and orbit video from a trained PLY."""

from __future__ import annotations

import argparse

from gaussian_splatting.offline_render import load_model_from_ply, render_orbit_video, render_views
from gaussian_splatting.procedural import make_orbit_cameras


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ply", required=True)
    p.add_argument("--out", default="results/render")
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--height", type=int, default=256)
    p.add_argument("--frames", type=int, default=30)
    p.add_argument("--video", action="store_true")
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    model = load_model_from_ply(args.ply, device=args.device)
    if args.video:
        render_orbit_video(
            model,
            f"{args.out}/orbit.mp4",
            width=args.width,
            height=args.height,
            n_frames=args.frames,
        )
    else:
        cams = make_orbit_cameras(args.frames, args.width, args.height)
        render_views(model, cams, args.out)


if __name__ == "__main__":
    main()
