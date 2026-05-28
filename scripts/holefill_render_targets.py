#!/usr/bin/env python3
"""Hole-fill stage 1: render RGB + alpha + depth at the worst-hole views.

Alpha marks where the splat has (almost) no geometry; those pixels are true holes
that the photometric loss cannot fix. We save the render, alpha, and depth so a
diffusion model can hallucinate content and we can back-project it to 3D.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import torch
from gsplat import rasterization

from lyra_2._src.inference.vipe_da3_gs_recon import _load_gaussian_ply_to_gaussians


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input_ply", required=True)
    p.add_argument("--cameras_npz", required=True)
    p.add_argument("--audit_metrics", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--num_views", type=int, default=6)
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    out = Path(args.output_dir).expanduser().resolve()
    (out / "rgb").mkdir(parents=True, exist_ok=True)
    (out / "data").mkdir(parents=True, exist_ok=True)

    cams = np.load(args.cameras_npz)
    w2c = cams["w2c_da3"].astype(np.float32)
    k = cams["intrinsics_da3"].astype(np.float32)
    da3_render_idx = cams["indices_da3"]
    H = int(round(float(k[0, 1, 2]) * 2)); W = int(round(float(k[0, 0, 2]) * 2))

    metrics = json.loads(Path(args.audit_metrics).read_text())
    worst_render = [int(v["view_index"]) for v in metrics["worst_views"][: args.num_views]]
    da3_sel = sorted({int(np.argmin(np.abs(da3_render_idx - wr))) for wr in worst_render})

    g = _load_gaussian_ply_to_gaussians(str(Path(args.input_ply).expanduser()), device=device)
    quats = g.rotations[0] / g.rotations[0].norm(dim=-1, keepdim=True).clamp_min(1e-9)
    bg = torch.zeros((1, 3), device=device)
    w2c_t = torch.from_numpy(w2c).to(device); k_t = torch.from_numpy(k).to(device)

    sel_w2c, sel_k = [], []
    with torch.no_grad():
        for n, v in enumerate(da3_sel):
            col, alpha, _ = rasterization(
                means=g.means[0], quats=quats, scales=g.scales[0],
                opacities=g.opacities[0].reshape(-1), colors=g.harmonics[0].permute(0, 2, 1).contiguous(),
                viewmats=w2c_t[v : v + 1], Ks=k_t[v : v + 1], backgrounds=bg,
                render_mode="RGB+ED", width=W, height=H, packed=False, sh_degree=0,
            )
            rgb = col[0, ..., :3].clamp(0, 1).cpu().numpy()
            depth = col[0, ..., 3].cpu().numpy().astype(np.float32)
            a = alpha[0, ..., 0].clamp(0, 1).cpu().numpy().astype(np.float32)
            iio.imwrite(out / "rgb" / f"view_{n:03d}.png", (rgb * 255).astype(np.uint8))
            np.savez(out / "data" / f"view_{n:03d}.npz", alpha=a, depth=depth)
            sel_w2c.append(w2c[v]); sel_k.append(k[v])
    np.savez(out / "poses.npz", w2c=np.stack(sel_w2c).astype(np.float32),
             K=np.stack(sel_k).astype(np.float32),
             image_height=np.array(H), image_width=np.array(W))
    print(f"[holefill] rendered {len(da3_sel)} worst-hole views -> {out}")
    # report hole fraction
    for n in range(len(da3_sel)):
        a = np.load(out / "data" / f"view_{n:03d}.npz")["alpha"]
        print(f"  view_{n:03d}: hole_frac(alpha<0.5)={float((a<0.5).mean()):.4f}")


if __name__ == "__main__":
    main()
