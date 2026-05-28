#!/usr/bin/env python3
"""Inverse-rendered per-Gaussian uncertainty field.

Learns a per-Gaussian confidence scalar by inverse-rendering the multi-view
photometric residual: a Gaussian is confident if the pixels it splats into
consistently match the input frames across all views. Unlike a 2D image-space
heuristic, the confidence lives in 3D (per Gaussian) via the splatting operator
itself, so it can drive both view selection and an anchored refinement where
only low-confidence Gaussians are reshaped by a generative prior.

Outputs:
  - confidence.npy : float32 [N] in [0,1], aligned to the input PLY load order
  - uncertainty.mp4: visualization (red = uncertain) over the training views
"""

from __future__ import annotations

import argparse
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from gsplat import rasterization

from lyra_2._src.inference.vipe_da3_gs_recon import _load_gaussian_ply_to_gaussians


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input_ply", required=True)
    p.add_argument("--cameras_npz", required=True)
    p.add_argument("--video", required=True)
    p.add_argument("--out_confidence", required=True)
    p.add_argument("--out_video", default=None)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--downscale", type=float, default=2.0)
    p.add_argument("--resid_scale", type=float, default=0.12)
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def load_frames(video, indices, hw, device):
    th, tw = hw
    want = {int(i) for i in indices}
    cache = {}
    for idx, fr in enumerate(iio.imiter(video)):
        if idx in want:
            cache[idx] = fr
        if len(cache) == len(want):
            break
    out = []
    for i in indices:
        t = torch.from_numpy(cache[int(i)]).to(device, torch.float32).permute(2, 0, 1) / 255.0
        if t.shape[-2:] != (th, tw):
            t = F.interpolate(t.unsqueeze(0), size=(th, tw), mode="bilinear", align_corners=False)[0]
        out.append(t)
    return torch.stack(out)


def main() -> None:
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    cams = np.load(args.cameras_npz)
    w2c = torch.from_numpy(cams["w2c_da3"].astype(np.float32)).to(device)
    k = cams["intrinsics_da3"].astype(np.float32)
    indices = cams["indices_da3"].astype(np.int64)
    base_h = int(round(float(k[0, 1, 2]) * 2))
    base_w = int(round(float(k[0, 0, 2]) * 2))
    th, tw = int(round(base_h / args.downscale)), int(round(base_w / args.downscale))
    k2 = k.copy()
    k2[:, 0, :] *= tw / base_w
    k2[:, 1, :] *= th / base_h
    ks = torch.from_numpy(k2).to(device)
    frames = load_frames(args.video, indices, (th, tw), device)
    n_views = frames.shape[0]

    g = _load_gaussian_ply_to_gaussians(str(Path(args.input_ply).expanduser()), device=device)
    means = g.means[0]
    scales = g.scales[0]
    quats = g.rotations[0] / g.rotations[0].norm(dim=-1, keepdim=True).clamp_min(1e-9)
    opac = g.opacities[0].reshape(-1)
    sh = g.harmonics[0].permute(0, 2, 1).contiguous()  # [N,1,3]
    n_gauss = means.shape[0]
    print(f"[uncertainty] gaussians={n_gauss} views={n_views} at {th}x{tw}")

    logit_c = nn.Parameter(torch.zeros(n_gauss, device=device))  # conf=0.5 init
    opt = torch.optim.Adam([logit_c], lr=0.05)
    bg = torch.zeros((1, 3), device=device)

    for epoch in range(args.epochs):
        order = np.random.permutation(n_views)
        running = 0.0
        for v in order:
            v = int(v)
            with torch.no_grad():
                rgb, _a, _i = rasterization(
                    means=means, quats=quats, scales=scales, opacities=opac, colors=sh,
                    viewmats=w2c[v : v + 1], Ks=ks[v : v + 1], backgrounds=bg,
                    render_mode="RGB", width=tw, height=th, packed=False, sh_degree=0,
                )
                render = rgb[0, ..., :3].permute(2, 0, 1).clamp(0, 1)
                resid = (render - frames[v]).abs().mean(0)  # [H,W] in [0,1]
                target_conf = torch.exp(-(resid / args.resid_scale)).clamp(0, 1)  # high where low error

            conf = torch.sigmoid(logit_c)
            conf_colors = conf.reshape(-1, 1, 1).expand(-1, 1, 3).contiguous()
            cmap, _a2, _i2 = rasterization(
                means=means, quats=quats, scales=scales, opacities=opac, colors=conf_colors,
                viewmats=w2c[v : v + 1], Ks=ks[v : v + 1], backgrounds=bg,
                render_mode="RGB", width=tw, height=th, packed=False, sh_degree=0,
            )
            conf_img = cmap[0, ..., 0]  # [H,W]
            loss = F.mse_loss(conf_img, target_conf)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            running += loss.item()
        print(f"[uncertainty] epoch={epoch+1} mean_loss={running/n_views:.5f} "
              f"conf_mean={torch.sigmoid(logit_c).mean().item():.3f}")

    conf = torch.sigmoid(logit_c).detach().cpu().numpy().astype(np.float32)
    Path(args.out_confidence).parent.mkdir(parents=True, exist_ok=True)
    np.save(args.out_confidence, conf)
    print(f"[uncertainty] saved confidence -> {args.out_confidence} "
          f"(min={conf.min():.3f} mean={conf.mean():.3f} max={conf.max():.3f})")

    if args.out_video:
        conf_t = torch.sigmoid(logit_c).detach()
        red = torch.tensor([1.0, 0.0, 0.0], device=device)
        out = []
        with torch.no_grad():
            for v in range(n_views):
                colmap = (1.0 - conf_t).reshape(-1, 1, 1) * red.reshape(1, 1, 3)
                cmap, _a, _i = rasterization(
                    means=means, quats=quats, scales=scales, opacities=opac,
                    colors=colmap.contiguous(), viewmats=w2c[v : v + 1], Ks=ks[v : v + 1],
                    backgrounds=bg, render_mode="RGB", width=tw, height=th, packed=False, sh_degree=0,
                )
                heat = cmap[0, ..., :3].clamp(0, 1)
                blend = (0.5 * frames[v].permute(1, 2, 0) + 0.5 * heat).clamp(0, 1)
                out.append(blend.mul(255).byte().cpu().numpy())
        iio.imwrite(args.out_video, np.stack(out), fps=16)
        print(f"[uncertainty] saved viz -> {args.out_video}")


if __name__ == "__main__":
    main()
