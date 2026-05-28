#!/usr/bin/env python3
"""Hole-fill with depth-consistent (multi-view-verified) Gaussian injection.

Same as holefill_distill.py, but before keeping a candidate hole-Gaussian we
verify it against many reference views: reject any candidate that would sit in
*front* of geometry another view already renders correctly (those are the ones
that contaminate observed regions). Candidates in genuinely empty/occluded space
are kept. Goal: holes down, observed PSNR unchanged.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import imageio.v3 as iio
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from gsplat import rasterization
from scipy import ndimage

from lyra_2._src.inference.vipe_da3_gs_recon import _load_gaussian_ply_to_gaussians

SH_C0 = 0.28209479177387814


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input_ply", required=True)
    p.add_argument("--cameras_npz", required=True)
    p.add_argument("--video", required=True)
    p.add_argument("--holefill_dir", required=True)
    p.add_argument("--filled_dir", required=True)
    p.add_argument("--output_ply", required=True)
    p.add_argument("--preview", default=None)
    p.add_argument("--alpha_tau", type=float, default=0.5)
    p.add_argument("--max_seed_per_view", type=int, default=40000)
    p.add_argument("--num_ref_views", type=int, default=32)
    p.add_argument("--margin_frac", type=float, default=0.03)
    p.add_argument("--ref_alpha_tau", type=float, default=0.5)
    p.add_argument("--iters", type=int, default=1500)
    p.add_argument("--hole_prob", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def inpaint_depth(depth, valid):
    if valid.all():
        return depth
    idx = ndimage.distance_transform_edt(~valid, return_distances=False, return_indices=True)
    return depth[tuple(idx)]


def backproject(u, v, z, K, c2w):
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    x = (u - cx) / fx * z; y = (v - cy) / fy * z
    cam = np.stack([x, y, z, np.ones_like(z)], axis=1)
    return (c2w @ cam.T).T[:, :3].astype(np.float32)


def gaussian_window(ws, sigma, device):
    c = torch.arange(ws, device=device) - ws // 2
    g = torch.exp(-(c**2) / (2 * sigma**2)); g = (g / g.sum()).unsqueeze(0)
    return (g.t() @ g).unsqueeze(0).unsqueeze(0)


def inv_sigmoid_np(x):
    x = np.clip(x, 1e-6, 1 - 1e-6); return np.log(x / (1 - x))


def load_real_frames(video, indices, hw, device):
    th, tw = hw; want = {int(i) for i in indices}; cache = {}
    for idx, fr in enumerate(iio.imiter(video)):
        if idx in want: cache[idx] = fr
        if len(cache) == len(want): break
    out = []
    for i in indices:
        t = torch.from_numpy(cache[int(i)]).to(device, torch.float32).permute(2, 0, 1) / 255.0
        if t.shape[-2:] != (th, tw):
            t = F.interpolate(t.unsqueeze(0), size=(th, tw), mode="bilinear", align_corners=False)[0]
        out.append(t)
    return torch.stack(out)


@torch.no_grad()
def verify_visibility(points, ref_w2c, ref_K, ref_depth, ref_alpha, margin, alpha_tau):
    """Return keep-mask: True if `points` are NOT in front of any ref geometry."""
    device = points.device
    N = points.shape[0]
    Hh, Ww = ref_depth.shape[-2:]
    viol = torch.zeros(N, dtype=torch.bool, device=device)
    ones = torch.ones((N, 1), device=device)
    ph = torch.cat([points, ones], dim=1)  # [N,4]
    for r in range(ref_w2c.shape[0]):
        cam = (ref_w2c[r] @ ph.T).T  # [N,4]
        z = cam[:, 2]
        front = z > 1e-4
        K = ref_K[r]
        u = (K[0, 0] * cam[:, 0] / z.clamp_min(1e-6) + K[0, 2])
        v = (K[1, 1] * cam[:, 1] / z.clamp_min(1e-6) + K[1, 2])
        ui = u.round().long(); vi = v.round().long()
        inb = front & (ui >= 0) & (ui < Ww) & (vi >= 0) & (vi < Hh)
        ui_c = ui.clamp(0, Ww - 1); vi_c = vi.clamp(0, Hh - 1)
        d_ref = ref_depth[r][vi_c, ui_c]
        a_ref = ref_alpha[r][vi_c, ui_c]
        # candidate is IN FRONT of existing geometry seen by this ref view -> contaminating
        in_front = inb & (a_ref > alpha_tau) & (z < d_ref - margin)
        viol = viol | in_front
    return ~viol


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    hf = Path(args.holefill_dir).expanduser()
    poses = np.load(hf / "poses.npz")
    t_w2c = poses["w2c"].astype(np.float32); t_k = poses["K"].astype(np.float32)
    H = int(poses["image_height"]); W = int(poses["image_width"])
    t_c2w = np.linalg.inv(t_w2c)
    filled_paths = sorted(Path(args.filled_dir).expanduser().glob("view_*.png"))

    g = _load_gaussian_ply_to_gaussians(str(Path(args.input_ply).expanduser()), device=device)
    quats0 = g.rotations[0] / g.rotations[0].norm(dim=-1, keepdim=True).clamp_min(1e-9)
    bg = torch.zeros((1, 3), device=device)

    base_means = g.means[0].detach().cpu().numpy()
    base_logscale = g.scales[0].clamp_min(1e-9).log().detach().cpu().numpy()
    base_quats = g.rotations[0].detach().cpu().numpy()
    base_oplogit = inv_sigmoid_np(g.opacities[0].reshape(-1).detach().cpu().numpy())
    base_dc = g.harmonics[0][:, :, 0].detach().cpu().numpy()

    # --- reference depth/alpha maps for visibility verification ---
    cams = np.load(args.cameras_npz)
    indices = cams["indices_da3"].astype(np.int64)
    real_w2c_np = cams["w2c_da3"].astype(np.float32)
    real_k_np = cams["intrinsics_da3"].astype(np.float32)
    ref_sel = np.linspace(0, real_w2c_np.shape[0] - 1, args.num_ref_views, dtype=np.int64)
    ref_w2c = torch.from_numpy(real_w2c_np[ref_sel]).to(device)
    ref_K = torch.from_numpy(real_k_np[ref_sel]).to(device)
    ref_depth, ref_alpha = [], []
    with torch.no_grad():
        for r in range(ref_w2c.shape[0]):
            col, alpha, _ = rasterization(
                means=g.means[0], quats=quats0, scales=g.scales[0],
                opacities=g.opacities[0].reshape(-1), colors=g.harmonics[0].permute(0, 2, 1).contiguous(),
                viewmats=ref_w2c[r : r + 1], Ks=ref_K[r : r + 1], backgrounds=bg,
                render_mode="RGB+ED", width=W, height=H, packed=False, sh_degree=0)
            ref_depth.append(col[0, ..., 3]); ref_alpha.append(alpha[0, ..., 0])
    ref_depth = torch.stack(ref_depth); ref_alpha = torch.stack(ref_alpha)
    med_depth = float(ref_depth[ref_alpha > args.ref_alpha_tau].median().item())
    margin = args.margin_frac * med_depth
    print(f"[holefill-dc] {ref_w2c.shape[0]} ref views, med_depth={med_depth:.3f}, margin={margin:.4f}")

    # --- gather candidate hole points across target views ---
    cand_pts, cand_dc, cand_scale = [], [], []
    masks_t, filled_t = [], []
    for n in range(len(filled_paths)):
        data = np.load(hf / "data" / f"view_{n:03d}.npz")
        alpha = data["alpha"]; depth = data["depth"]
        filled = iio.imread(filled_paths[n])[..., :3].astype(np.float32) / 255.0
        if filled.shape[:2] != (H, W):
            filled = cv2.resize(filled, (W, H), interpolation=cv2.INTER_AREA)
        hole = alpha < args.alpha_tau
        masks_t.append(torch.from_numpy(hole.astype(np.float32)).to(device))
        filled_t.append(torch.from_numpy(filled).to(device).permute(2, 0, 1))
        if hole.sum() == 0:
            continue
        valid = (alpha >= args.alpha_tau) & (depth > 0) & np.isfinite(depth)
        depth_f = inpaint_depth(np.nan_to_num(depth, nan=0.0), valid)
        vv, uu = np.where(hole)
        if len(uu) > args.max_seed_per_view:
            sub = np.random.choice(len(uu), args.max_seed_per_view, replace=False); uu, vv = uu[sub], vv[sub]
        z = depth_f[vv, uu]
        z = np.where((z <= 0) | ~np.isfinite(z), med_depth, z)
        pts = backproject(uu.astype(np.float32), vv.astype(np.float32), z.astype(np.float32), t_k[n], t_c2w[n])
        cols = filled[vv, uu]
        sc = np.log(np.maximum(z / t_k[n][0, 0] * 1.5, 1e-4))
        cand_pts.append(pts); cand_dc.append(((cols - 0.5) / SH_C0).astype(np.float32))
        cand_scale.append(np.stack([sc, sc, sc], axis=1).astype(np.float32))

    cand_pts = np.concatenate(cand_pts, 0); cand_dc = np.concatenate(cand_dc, 0); cand_scale = np.concatenate(cand_scale, 0)
    n_cand = cand_pts.shape[0]
    keep = verify_visibility(torch.from_numpy(cand_pts).to(device), ref_w2c, ref_K, ref_depth, ref_alpha, margin, args.ref_alpha_tau)
    keep_np = keep.cpu().numpy()
    n_keep = int(keep_np.sum())
    print(f"[holefill-dc] candidates={n_cand} kept={n_keep} rejected={n_cand-n_keep} ({100*(n_cand-n_keep)/max(n_cand,1):.1f}% in front of geometry)")

    cand_pts, cand_dc, cand_scale = cand_pts[keep_np], cand_dc[keep_np], cand_scale[keep_np]
    n_new = cand_pts.shape[0]
    q = np.zeros((n_new, 4), np.float32); q[:, 0] = 1.0
    new_oplogit = np.full((n_new,), inv_sigmoid_np(np.array(0.7)), np.float32)

    n_base = base_means.shape[0]
    means = np.concatenate([base_means, cand_pts], 0)
    logscale = np.concatenate([base_logscale, cand_scale], 0)
    quats = np.concatenate([base_quats, q], 0)
    oplogit = np.concatenate([base_oplogit, new_oplogit], 0)
    dc = np.concatenate([base_dc, cand_dc], 0)

    params = nn.ParameterDict({
        "means": nn.Parameter(torch.from_numpy(means).to(device)),
        "scales": nn.Parameter(torch.from_numpy(logscale).to(device)),
        "quats": nn.Parameter(torch.from_numpy(quats).to(device)),
        "opacities": nn.Parameter(torch.from_numpy(oplogit).to(device)),
        "sh0": nn.Parameter(torch.from_numpy(dc).to(device)[:, None, :].contiguous()),
    }).to(device)
    train_mask = torch.zeros(means.shape[0], device=device); train_mask[n_base:] = 1.0
    params["means"].register_hook(lambda gr: gr * train_mask[:, None])
    params["scales"].register_hook(lambda gr: gr * train_mask[:, None])
    params["quats"].register_hook(lambda gr: gr * train_mask[:, None])
    params["opacities"].register_hook(lambda gr: gr * train_mask)
    params["sh0"].register_hook(lambda gr: gr * train_mask[:, None, None])

    lrs = {"means": 5e-4, "scales": 1e-2, "quats": 2e-3, "opacities": 5e-2, "sh0": 5e-3}
    opt = torch.optim.Adam([{"params": params[n], "lr": lrs[n]} for n in params], eps=1e-15)

    real_frames = load_real_frames(args.video, indices, (H, W), device)
    real_w2c = torch.from_numpy(real_w2c_np).to(device); real_k = torch.from_numpy(real_k_np).to(device)
    n_real = real_frames.shape[0]
    tw2c = torch.from_numpy(t_w2c).to(device); tk = torch.from_numpy(t_k).to(device)
    window = gaussian_window(11, 1.5, device)
    n_targets = len(filled_paths)

    def render(vw, vk):
        c, _a, _i = rasterization(
            means=params["means"],
            quats=params["quats"] / params["quats"].norm(dim=-1, keepdim=True).clamp_min(1e-9),
            scales=params["scales"].exp(), opacities=torch.sigmoid(params["opacities"]),
            colors=params["sh0"], viewmats=vw, Ks=vk, backgrounds=bg,
            render_mode="RGB", width=W, height=H, packed=False, sh_degree=0)
        return c[0, ..., :3].permute(2, 0, 1).clamp(0, 1)

    order, cur = np.arange(n_real), 0
    for step in range(args.iters):
        if n_new > 0 and np.random.rand() < args.hole_prob:
            j = int(np.random.randint(n_targets))
            r = render(tw2c[j : j + 1], tk[j : j + 1]); mask = masks_t[j]
            loss = ((r - filled_t[j]).abs() * mask).sum() / (mask.sum() * 3 + 1e-6)
        else:
            if cur == 0: np.random.shuffle(order)
            v = int(order[cur]); cur = (cur + 1) % n_real
            r = render(real_w2c[v : v + 1], real_k[v : v + 1]); loss = (r - real_frames[v]).abs().mean()
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if (step + 1) % 300 == 0 or step == args.iters - 1:
            print(f"[holefill-dc] step={step+1} loss={loss.item():.4f}")

    import sys
    sys.path.append("/root/lyra/Lyra-2/lyra_2/_src/inference/depth_anything_3/src")
    from depth_anything_3.utils.gsply_helpers import export_ply
    with torch.no_grad():
        export_ply(
            means=params["means"].detach(), scales=params["scales"].exp().detach(),
            rotations=(params["quats"] / params["quats"].norm(dim=-1, keepdim=True).clamp_min(1e-9)).detach(),
            harmonics=rearrange(params["sh0"].detach(), "g n xyz -> g xyz n"),
            opacities=params["opacities"].detach(), path=Path(args.output_ply).expanduser(),
            shift_and_scale=False, save_sh_dc_only=True)
    print(f"[holefill-dc] saved -> {args.output_ply} (total {params['means'].shape[0]})")

    if args.preview and "w2c_render" in cams:
        w2c_r = torch.from_numpy(cams["w2c_render"].astype(np.float32)).to(device)
        k_r = cams["intrinsics_vipe"] if "intrinsics_vipe" in cams else cams["intrinsics_da3"]
        k_r = torch.from_numpy(k_r.astype(np.float32)).to(device)
        if k_r.shape[0] != w2c_r.shape[0]:
            k_r = k_r[:1].repeat(w2c_r.shape[0], 1, 1)
        sky = torch.tensor([[0.53, 0.71, 0.86]], device=device); out = []
        with torch.no_grad():
            for i in range(w2c_r.shape[0]):
                c, _a, _i = rasterization(
                    means=params["means"],
                    quats=params["quats"] / params["quats"].norm(dim=-1, keepdim=True).clamp_min(1e-9),
                    scales=params["scales"].exp(), opacities=torch.sigmoid(params["opacities"]),
                    colors=params["sh0"], viewmats=w2c_r[i : i + 1], Ks=k_r[i : i + 1],
                    backgrounds=sky, render_mode="RGB", width=W, height=H, packed=False, sh_degree=0)
                out.append(c[0, ..., :3].clamp(0, 1).mul(255).byte().cpu().numpy())
        iio.imwrite(args.preview, np.stack(out), fps=16)
        print(f"[holefill-dc] preview -> {args.preview}")


if __name__ == "__main__":
    main()
