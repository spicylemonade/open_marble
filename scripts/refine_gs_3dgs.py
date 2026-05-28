#!/usr/bin/env python3
"""Per-scene 3DGS optimization to sharpen a feed-forward Gaussian splat.

The DA3 feed-forward splat is only an initialization. This refiner optimizes the
Gaussian parameters against the generated frames (L1 + D-SSIM), the canonical
3DGS objective (Kerbl et al. 2023), and periodically prunes oversized/low-opacity
Gaussians (anti-bloat, Mip-Splatting-style) to reduce smearing.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange
from gsplat import rasterization

from lyra_2._src.inference.vipe_da3_gs_recon import _load_gaussian_ply_to_gaussians


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_ply", required=True)
    parser.add_argument("--cameras_npz", required=True)
    parser.add_argument("--video", required=True)
    parser.add_argument("--output_ply", required=True)
    parser.add_argument("--iters", type=int, default=2000)
    parser.add_argument("--downscale", type=float, default=1.0)
    parser.add_argument("--lr_means", type=float, default=2e-4)
    parser.add_argument("--lr_scales", type=float, default=5e-3)
    parser.add_argument("--lr_quats", type=float, default=1e-3)
    parser.add_argument("--lr_opacity", type=float, default=2e-2)
    parser.add_argument("--lr_sh", type=float, default=2.5e-3)
    parser.add_argument("--ssim_weight", type=float, default=0.2)
    parser.add_argument("--scale_reg", type=float, default=1e-2,
                        help="Penalty on large Gaussian scales (anti-smear).")
    parser.add_argument("--prune_every", type=int, default=400)
    parser.add_argument("--prune_opacity", type=float, default=0.05)
    parser.add_argument("--prune_scale_percentile", type=float, default=99.5)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def gaussian_window(window_size: int, sigma: float, device) -> torch.Tensor:
    coords = torch.arange(window_size, device=device) - window_size // 2
    g = torch.exp(-(coords**2) / (2 * sigma**2))
    g = (g / g.sum()).unsqueeze(0)
    return (g.t() @ g).unsqueeze(0).unsqueeze(0)  # [1,1,W,W]


def ssim(img1: torch.Tensor, img2: torch.Tensor, window: torch.Tensor) -> torch.Tensor:
    # img: [1,3,H,W]
    channels = img1.shape[1]
    win = window.expand(channels, 1, window.shape[-2], window.shape[-1])
    pad = window.shape[-1] // 2
    mu1 = F.conv2d(img1, win, padding=pad, groups=channels)
    mu2 = F.conv2d(img2, win, padding=pad, groups=channels)
    mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2
    sigma1_sq = F.conv2d(img1 * img1, win, padding=pad, groups=channels) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, win, padding=pad, groups=channels) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, win, padding=pad, groups=channels) - mu1_mu2
    c1, c2 = 0.01**2, 0.03**2
    ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    )
    return ssim_map.mean()


def load_frames(video: str, indices: np.ndarray, target_hw, device) -> torch.Tensor:
    th, tw = target_hw
    wanted = set(int(i) for i in indices)
    frames_by_idx: dict[int, np.ndarray] = {}
    for idx, frame in enumerate(iio.imiter(video)):
        if idx in wanted:
            frames_by_idx[idx] = frame
        if len(frames_by_idx) == len(wanted):
            break
    out = []
    for i in indices:
        frame = frames_by_idx[int(i)]
        t = torch.from_numpy(frame).to(device=device, dtype=torch.float32).permute(2, 0, 1) / 255.0
        if t.shape[-2:] != (th, tw):
            t = F.interpolate(t.unsqueeze(0), size=(th, tw), mode="bilinear", align_corners=False)[0]
        out.append(t)
    return torch.stack(out)  # [V,3,H,W]


def inverse_sigmoid(x: torch.Tensor) -> torch.Tensor:
    x = x.clamp(1e-6, 1 - 1e-6)
    return torch.log(x / (1 - x))


def build_optimizer(params: dict, args) -> torch.optim.Optimizer:
    return torch.optim.Adam(
        [
            {"params": [params["means"]], "lr": args.lr_means},
            {"params": [params["log_scales"]], "lr": args.lr_scales},
            {"params": [params["quats"]], "lr": args.lr_quats},
            {"params": [params["opacity_logit"]], "lr": args.lr_opacity},
            {"params": [params["sh"]], "lr": args.lr_sh},
        ],
        eps=1e-15,
    )


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    cameras = np.load(args.cameras_npz)
    w2c = torch.from_numpy(cameras["w2c_da3"].astype(np.float32)).to(device)
    k = cameras["intrinsics_da3"].astype(np.float32)
    indices = cameras["indices_da3"].astype(np.int64)

    base_h = int(round(float(k[0, 1, 2]) * 2))
    base_w = int(round(float(k[0, 0, 2]) * 2))
    th = int(round(base_h / args.downscale))
    tw = int(round(base_w / args.downscale))
    k_scaled = k.copy()
    k_scaled[:, 0, :] *= tw / base_w
    k_scaled[:, 1, :] *= th / base_h
    ks = torch.from_numpy(k_scaled).to(device)

    frames = load_frames(args.video, indices, (th, tw), device)
    num_views = frames.shape[0]
    print(f"[refine] {num_views} views at {th}x{tw}")

    gaussians = _load_gaussian_ply_to_gaussians(str(Path(args.input_ply).expanduser()), device=device)
    means = gaussians.means[0].contiguous()
    scales = gaussians.scales[0].contiguous()
    quats = gaussians.rotations[0].contiguous()
    opacity = gaussians.opacities[0].reshape(-1).contiguous()
    sh = rearrange(gaussians.harmonics[0], "g xyz n -> g n xyz").contiguous()
    sh_degree = int(round(sh.shape[1] ** 0.5)) - 1
    print(f"[refine] init gaussians={means.shape[0]} sh_degree={sh_degree}")

    params = {
        "means": means.clone().requires_grad_(True),
        "log_scales": scales.clamp_min(1e-9).log().clone().requires_grad_(True),
        "quats": quats.clone().requires_grad_(True),
        "opacity_logit": inverse_sigmoid(opacity).clone().requires_grad_(True),
        "sh": sh.clone().requires_grad_(True),
    }
    optimizer = build_optimizer(params, args)
    window = gaussian_window(11, 1.5, device)
    bg = torch.zeros((1, 3), device=device)

    order = np.arange(num_views)
    cursor = 0
    for it in range(1, args.iters + 1):
        if cursor == 0:
            np.random.shuffle(order)
        view = int(order[cursor])
        cursor = (cursor + 1) % num_views

        scales_act = params["log_scales"].exp()
        quats_act = params["quats"] / params["quats"].norm(dim=-1, keepdim=True).clamp_min(1e-9)
        opacity_act = torch.sigmoid(params["opacity_logit"])

        colors, _alphas, _info = rasterization(
            means=params["means"],
            quats=quats_act,
            scales=scales_act,
            opacities=opacity_act,
            colors=params["sh"],
            viewmats=w2c[view : view + 1],
            Ks=ks[view : view + 1],
            backgrounds=bg,
            render_mode="RGB",
            width=tw,
            height=th,
            packed=False,
            sh_degree=sh_degree,
        )
        render = colors[0, ..., :3].permute(2, 0, 1).clamp(0.0, 1.0).unsqueeze(0)
        gt = frames[view : view + 1]

        l1 = (render - gt).abs().mean()
        dssim = 1.0 - ssim(render, gt, window)
        scale_pen = scales_act.mean() * args.scale_reg
        loss = (1.0 - args.ssim_weight) * l1 + args.ssim_weight * dssim + scale_pen

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if it % args.prune_every == 0 or it == args.iters:
            with torch.no_grad():
                opacity_act = torch.sigmoid(params["opacity_logit"])
                scales_act = params["log_scales"].exp()
                max_scale = scales_act.max(dim=-1).values
                thr = torch.quantile(max_scale.float(), args.prune_scale_percentile / 100.0)
                keep = (opacity_act > args.prune_opacity) & (max_scale <= thr)
                kept = int(keep.sum().item())
                if kept < keep.numel() and kept > 1000:
                    params = {
                        "means": params["means"][keep].detach().clone().requires_grad_(True),
                        "log_scales": params["log_scales"][keep].detach().clone().requires_grad_(True),
                        "quats": params["quats"][keep].detach().clone().requires_grad_(True),
                        "opacity_logit": params["opacity_logit"][keep].detach().clone().requires_grad_(True),
                        "sh": params["sh"][keep].detach().clone().requires_grad_(True),
                    }
                    optimizer = build_optimizer(params, args)
            print(f"[refine] it={it} loss={loss.item():.4f} l1={l1.item():.4f} dssim={dssim.item():.4f} gaussians={params['means'].shape[0]}")

    # export refined PLY using the repo's writer for format compatibility
    import sys
    sys.path.append("/root/lyra/Lyra-2/lyra_2/_src/inference/depth_anything_3/src")
    from depth_anything_3.utils.gsply_helpers import export_ply

    with torch.no_grad():
        export_ply(
            means=params["means"].detach(),
            scales=params["log_scales"].exp().detach(),
            rotations=(params["quats"] / params["quats"].norm(dim=-1, keepdim=True).clamp_min(1e-9)).detach(),
            harmonics=rearrange(params["sh"].detach(), "g n xyz -> g xyz n"),
            opacities=inverse_sigmoid(torch.sigmoid(params["opacity_logit"])).detach(),
            path=Path(args.output_ply).expanduser(),
            shift_and_scale=False,
            save_sh_dc_only=True,
        )
    print(f"[refine] saved refined PLY -> {args.output_ply} ({params['means'].shape[0]} gaussians)")


if __name__ == "__main__":
    main()
