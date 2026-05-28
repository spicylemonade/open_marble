#!/usr/bin/env python3
"""Audit a Lyra/DA3 Gaussian scene for holes and blurry rendered viewpoints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import imageio.v3 as iio
import numpy as np
import torch
from einops import rearrange
from gsplat import rasterization

from lyra_2._src.inference.vipe_da3_gs_recon import _load_gaussian_ply_to_gaussians


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_ply", required=True)
    parser.add_argument("--cameras_npz", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--height", type=int, default=240)
    parser.add_argument("--width", type=int, default=416)
    parser.add_argument("--max_views", type=int, default=96)
    parser.add_argument("--alpha_threshold", type=float, default=0.5)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def pick_intrinsics(data: np.lib.npyio.NpzFile) -> np.ndarray:
    if "intrinsics_render" in data:
        return data["intrinsics_render"].astype(np.float32)
    if "intrinsics_vipe" in data:
        return data["intrinsics_vipe"].astype(np.float32)
    if "intrinsics_da3_pred" in data:
        k = data["intrinsics_da3_pred"].astype(np.float32)
        return np.repeat(k[:1], data["w2c_render"].shape[0], axis=0)
    raise KeyError("No render intrinsics found in cameras npz.")


def scale_intrinsics(k: np.ndarray, original_hw: tuple[int, int], target_hw: tuple[int, int]) -> np.ndarray:
    original_h, original_w = original_hw
    target_h, target_w = target_hw
    out = k.copy()
    out[:, 0, 0] *= target_w / original_w
    out[:, 0, 2] *= target_w / original_w
    out[:, 1, 1] *= target_h / original_h
    out[:, 1, 2] *= target_h / original_h
    return out


def colorize_alpha(alpha: np.ndarray, rgb: np.ndarray, threshold: float) -> np.ndarray:
    heat = np.zeros_like(rgb)
    weak = alpha < threshold
    heat[..., 0] = 255
    out = (0.65 * rgb + 0.35 * heat).astype(np.uint8)
    out[~weak] = rgb[~weak]
    return out


def laplacian_var(rgb_u8: np.ndarray) -> float:
    gray = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    cameras = np.load(args.cameras_npz)
    w2c = cameras["w2c_render"].astype(np.float32)
    intrinsics = pick_intrinsics(cameras)

    original_h = int(round(intrinsics[:, 1, 2].max() * 2))
    original_w = int(round(intrinsics[:, 0, 2].max() * 2))
    intrinsics = scale_intrinsics(intrinsics, (original_h, original_w), (args.height, args.width))

    if args.max_views > 0 and len(w2c) > args.max_views:
        indices = np.linspace(0, len(w2c) - 1, args.max_views, dtype=np.int32)
    else:
        indices = np.arange(len(w2c), dtype=np.int32)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    gaussians = _load_gaussian_ply_to_gaussians(str(Path(args.input_ply).expanduser()), device=device)
    sh = rearrange(gaussians.harmonics[0], "g xyz n -> g n xyz").contiguous()
    sh_degree = int(round(sh.shape[1] ** 0.5)) - 1

    metrics: list[dict[str, float | int]] = []
    rgb_frames: list[np.ndarray] = []
    alpha_frames: list[np.ndarray] = []

    for view_idx in indices:
        viewmat = torch.from_numpy(w2c[view_idx : view_idx + 1]).to(device=device)
        k = torch.from_numpy(intrinsics[view_idx : view_idx + 1]).to(device=device)
        bg = torch.zeros((1, 3), device=device, dtype=gaussians.means.dtype)

        colors, alphas, _info = rasterization(
            means=gaussians.means[0],
            quats=gaussians.rotations[0],
            scales=gaussians.scales[0],
            opacities=gaussians.opacities[0],
            colors=sh,
            viewmats=viewmat,
            Ks=k,
            backgrounds=bg,
            render_mode="RGB+ED",
            width=args.width,
            height=args.height,
            packed=False,
            sh_degree=sh_degree,
        )

        rgb = colors[0, ..., :3].clamp(0.0, 1.0).mul(255).byte().cpu().numpy()
        alpha = alphas[0, ..., 0].clamp(0.0, 1.0).cpu().numpy()
        weak_alpha = float((alpha < args.alpha_threshold).mean())
        very_low_alpha = float((alpha < 0.1).mean())
        sharp = laplacian_var(rgb)
        score = weak_alpha * 100.0 - min(sharp / 50.0, 20.0)

        metrics.append(
            {
                "view_index": int(view_idx),
                "weak_alpha_fraction": weak_alpha,
                "very_low_alpha_fraction": very_low_alpha,
                "mean_alpha": float(alpha.mean()),
                "laplacian_var": sharp,
                "badness_score": score,
            }
        )
        rgb_frames.append(rgb)
        alpha_frames.append(colorize_alpha(alpha, rgb, args.alpha_threshold))

    metrics_sorted = sorted(metrics, key=lambda item: float(item["badness_score"]), reverse=True)
    summary = {
        "input_ply": str(Path(args.input_ply).expanduser()),
        "cameras_npz": str(Path(args.cameras_npz).expanduser()),
        "sampled_views": len(metrics),
        "alpha_threshold": args.alpha_threshold,
        "mean_weak_alpha_fraction": float(np.mean([m["weak_alpha_fraction"] for m in metrics])),
        "mean_very_low_alpha_fraction": float(np.mean([m["very_low_alpha_fraction"] for m in metrics])),
        "mean_laplacian_var": float(np.mean([m["laplacian_var"] for m in metrics])),
        "worst_views": metrics_sorted[:10],
    }

    (output_dir / "metrics.json").write_text(json.dumps(summary, indent=2))
    iio.imwrite(output_dir / "render_rgb.mp4", np.stack(rgb_frames), fps=12)
    iio.imwrite(output_dir / "alpha_weak_heatmap.mp4", np.stack(alpha_frames), fps=12)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
