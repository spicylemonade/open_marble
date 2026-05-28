#!/usr/bin/env python3
"""Difix3D+ stage 1: render the current splat at weak + interpolated novel poses.

Saves rendered frames (to be diffusion-fixed) and their camera poses so the
fixed frames can later be distilled back into the splat as extra supervision.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import torch
from scipy.spatial.transform import Rotation, Slerp

from lyra_2._src.inference.vipe_da3_gs_recon import _load_gaussian_ply_to_gaussians
from gsplat import rasterization


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input_ply", required=True)
    p.add_argument("--cameras_npz", required=True)
    p.add_argument("--audit_metrics", default=None, help="audit metrics.json to pick weak views")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--num_weak", type=int, default=6)
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def interp_pose(c2w_a: np.ndarray, c2w_b: np.ndarray, t: float) -> np.ndarray:
    rots = Rotation.from_matrix(np.stack([c2w_a[:3, :3], c2w_b[:3, :3]]))
    slerp = Slerp([0.0, 1.0], rots)
    r = slerp([t])[0].as_matrix()
    pos = (1 - t) * c2w_a[:3, 3] + t * c2w_b[:3, 3]
    out = np.eye(4, dtype=np.float32)
    out[:3, :3] = r
    out[:3, 3] = pos
    return out


def main() -> None:
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.output_dir).expanduser().resolve()
    (out_dir / "input_views").mkdir(parents=True, exist_ok=True)

    cams = np.load(args.cameras_npz)
    w2c = cams["w2c_da3"].astype(np.float32)
    k = cams["intrinsics_da3"].astype(np.float32)
    n = w2c.shape[0]
    base_h = int(round(float(k[0, 1, 2]) * 2))
    base_w = int(round(float(k[0, 0, 2]) * 2))

    # weak da3-frame indices (map worst render indices to nearest da3 frame index)
    weak_da3 = list(range(max(0, n - args.num_weak), n))
    if args.audit_metrics and Path(args.audit_metrics).exists():
        metrics = json.loads(Path(args.audit_metrics).read_text())
        render_indices = cams["indices_da3"]
        worst_render = [int(v["view_index"]) for v in metrics["worst_views"][: args.num_weak]]
        weak_da3 = sorted({int(np.argmin(np.abs(render_indices - wr))) for wr in worst_render})

    c2w = np.linalg.inv(w2c)
    target_c2w = []
    for idx in weak_da3:
        target_c2w.append(c2w[idx])  # the weak pose itself
        nxt = min(idx + 1, n - 1)
        if nxt != idx:
            target_c2w.append(interp_pose(c2w[idx], c2w[nxt], 0.5))  # novel in-between
    target_c2w = np.stack(target_c2w).astype(np.float32)
    target_w2c = np.linalg.inv(target_c2w).astype(np.float32)
    target_k = np.repeat(k[:1], target_w2c.shape[0], axis=0)

    g = _load_gaussian_ply_to_gaussians(str(Path(args.input_ply).expanduser()), device=device)
    quats = g.rotations[0] / g.rotations[0].norm(dim=-1, keepdim=True).clamp_min(1e-9)
    bg = torch.zeros((1, 3), device=device)
    w2c_t = torch.from_numpy(target_w2c).to(device)
    k_t = torch.from_numpy(target_k).to(device)

    with torch.no_grad():
        for i in range(w2c_t.shape[0]):
            colors, _a, _i = rasterization(
                means=g.means[0], quats=quats, scales=g.scales[0],
                opacities=g.opacities[0].reshape(-1), colors=g.harmonics[0].permute(0, 2, 1).contiguous(),
                viewmats=w2c_t[i : i + 1], Ks=k_t[i : i + 1], backgrounds=bg,
                render_mode="RGB", width=base_w, height=base_h, packed=False, sh_degree=0,
            )
            img = colors[0, ..., :3].clamp(0, 1).mul(255).byte().cpu().numpy()
            iio.imwrite(out_dir / "input_views" / f"view_{i:03d}.png", img)

    np.savez(out_dir / "target_poses.npz", w2c=target_w2c, K=target_k,
             image_height=np.array(base_h), image_width=np.array(base_w))
    print(f"[difix] rendered {w2c_t.shape[0]} target views -> {out_dir/'input_views'}")
    print(f"[difix] saved poses -> {out_dir/'target_poses.npz'}")


if __name__ == "__main__":
    main()
