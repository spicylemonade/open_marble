#!/usr/bin/env python3
"""Confidence-anchored generative distillation (ablatable).

Distills diffusion-fixed views back into a splat, but scales each Gaussian's
update by its inverse-rendered uncertainty (1 - confidence): confident geometry
is anchored, only uncertain Gaussians are reshaped by the prior. No densify/prune
so the per-Gaussian confidence stays aligned. Use --mode to ablate.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from gsplat import rasterization

from lyra_2._src.inference.vipe_da3_gs_recon import _load_gaussian_ply_to_gaussians


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input_ply", required=True)
    p.add_argument("--cameras_npz", required=True)
    p.add_argument("--video", required=True)
    p.add_argument("--confidence_npy", required=True)
    p.add_argument("--extra_images_dir", required=True)
    p.add_argument("--extra_poses_npz", required=True)
    p.add_argument("--output_ply", required=True)
    p.add_argument("--preview", default=None)
    p.add_argument("--mode", choices=["uniform", "confidence"], default="confidence")
    p.add_argument("--iters", type=int, default=2500)
    p.add_argument("--extra_prob", type=float, default=0.35)
    p.add_argument("--ssim_weight", type=float, default=0.2)
    p.add_argument("--anchor_floor", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def gaussian_window(ws, sigma, device):
    c = torch.arange(ws, device=device) - ws // 2
    g = torch.exp(-(c**2) / (2 * sigma**2))
    g = (g / g.sum()).unsqueeze(0)
    return (g.t() @ g).unsqueeze(0).unsqueeze(0)


def ssim(a, b, window):
    ch = a.shape[1]
    win = window.expand(ch, 1, window.shape[-2], window.shape[-1])
    pad = window.shape[-1] // 2
    mu1 = F.conv2d(a, win, padding=pad, groups=ch); mu2 = F.conv2d(b, win, padding=pad, groups=ch)
    m1, m2, m12 = mu1 * mu1, mu2 * mu2, mu1 * mu2
    s1 = F.conv2d(a * a, win, padding=pad, groups=ch) - m1
    s2 = F.conv2d(b * b, win, padding=pad, groups=ch) - m2
    s12 = F.conv2d(a * b, win, padding=pad, groups=ch) - m12
    c1, c2 = 0.01**2, 0.03**2
    return (((2 * m12 + c1) * (2 * s12 + c2)) / ((m1 + m2 + c1) * (s1 + s2 + c2))).mean()


def inv_sigmoid(x):
    x = x.clamp(1e-6, 1 - 1e-6)
    return torch.log(x / (1 - x))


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


def scale_k(k, base_hw, tgt_hw):
    bh, bw = base_hw; th, tw = tgt_hw
    k2 = k.copy(); k2[:, 0, :] *= tw / bw; k2[:, 1, :] *= th / bh
    return k2


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    cams = np.load(args.cameras_npz)
    w2c = torch.from_numpy(cams["w2c_da3"].astype(np.float32)).to(device)
    k = cams["intrinsics_da3"].astype(np.float32)
    indices = cams["indices_da3"].astype(np.int64)
    base_h = int(round(float(k[0, 1, 2]) * 2)); base_w = int(round(float(k[0, 0, 2]) * 2))
    th, tw = base_h, base_w
    ks = torch.from_numpy(k).to(device)
    frames = load_frames(args.video, indices, (th, tw), device)
    n_views = frames.shape[0]

    g = _load_gaussian_ply_to_gaussians(str(Path(args.input_ply).expanduser()), device=device)
    n_gauss = g.means.shape[1]
    conf = torch.from_numpy(np.load(args.confidence_npy)).to(device).float()
    assert conf.shape[0] == n_gauss, f"confidence {conf.shape[0]} != gaussians {n_gauss}"

    params = nn.ParameterDict({
        "means": nn.Parameter(g.means[0].contiguous()),
        "scales": nn.Parameter(g.scales[0].clamp_min(1e-9).log().contiguous()),
        "quats": nn.Parameter(g.rotations[0].contiguous()),
        "opacities": nn.Parameter(inv_sigmoid(g.opacities[0].reshape(-1)).contiguous()),
        "sh0": nn.Parameter(g.harmonics[0].permute(0, 2, 1).contiguous()),
    }).to(device)

    # Confidence-anchored gradient scaling: high confidence -> tiny updates.
    if args.mode == "confidence":
        w = (1.0 - conf).clamp(min=args.anchor_floor)  # [N]
        params["means"].register_hook(lambda gr: gr * w[:, None])
        params["scales"].register_hook(lambda gr: gr * w[:, None])
        params["quats"].register_hook(lambda gr: gr * w[:, None])
        params["opacities"].register_hook(lambda gr: gr * w)
        params["sh0"].register_hook(lambda gr: gr * w[:, None, None])
        print(f"[distill] mode=confidence anchor_floor={args.anchor_floor} mean_w={w.mean().item():.3f}")
    else:
        print("[distill] mode=uniform (no confidence anchoring)")

    lrs = {"means": 2e-4, "scales": 5e-3, "quats": 1e-3, "opacities": 2e-2, "sh0": 2.5e-3}
    opt = torch.optim.Adam([{"params": params[n], "lr": lrs[n]} for n in params], eps=1e-15)

    # extra (diffusion-fixed) supervision views
    ep = np.load(args.extra_poses_npz)
    e_w2c = torch.from_numpy(ep["w2c"].astype(np.float32)).to(device)
    e_k = torch.from_numpy(scale_k(ep["K"].astype(np.float32), (base_h, base_w), (th, tw))).to(device)
    e_paths = sorted(Path(args.extra_images_dir).expanduser().glob("view_*.png"))
    e_imgs = []
    for pth in e_paths:
        im = torch.from_numpy(iio.imread(pth)).to(device, torch.float32).permute(2, 0, 1) / 255.0
        if im.shape[-2:] != (th, tw):
            im = F.interpolate(im.unsqueeze(0), size=(th, tw), mode="bilinear", align_corners=False)[0]
        e_imgs.append(im)
    n_extra = min(len(e_imgs), e_w2c.shape[0])
    extra_frames = torch.stack(e_imgs[:n_extra])
    print(f"[distill] gaussians={n_gauss} views={n_views} extra={n_extra} at {th}x{tw}")

    window = gaussian_window(11, 1.5, device)
    bg = torch.zeros((1, 3), device=device)
    order, cursor = np.arange(n_views), 0

    def render(vw, vk):
        c, _a, _i = rasterization(
            means=params["means"],
            quats=params["quats"] / params["quats"].norm(dim=-1, keepdim=True).clamp_min(1e-9),
            scales=params["scales"].exp(), opacities=torch.sigmoid(params["opacities"]),
            colors=params["sh0"], viewmats=vw, Ks=vk, backgrounds=bg,
            render_mode="RGB", width=tw, height=th, packed=False, sh_degree=0,
        )
        return c[0, ..., :3].permute(2, 0, 1).clamp(0, 1).unsqueeze(0)

    for step in range(args.iters):
        if n_extra > 0 and np.random.rand() < args.extra_prob:
            j = int(np.random.randint(n_extra))
            render_img = render(e_w2c[j : j + 1], e_k[j : j + 1]); gt = extra_frames[j : j + 1]
        else:
            if cursor == 0:
                np.random.shuffle(order)
            v = int(order[cursor]); cursor = (cursor + 1) % n_views
            render_img = render(w2c[v : v + 1], ks[v : v + 1]); gt = frames[v : v + 1]
        l1 = (render_img - gt).abs().mean()
        loss = (1 - args.ssim_weight) * l1 + args.ssim_weight * (1 - ssim(render_img, gt, window))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if (step + 1) % 500 == 0 or step == args.iters - 1:
            print(f"[distill] step={step+1} loss={loss.item():.4f} l1={l1.item():.4f}")

    import sys
    sys.path.append("/root/lyra/Lyra-2/lyra_2/_src/inference/depth_anything_3/src")
    from depth_anything_3.utils.gsply_helpers import export_ply
    with torch.no_grad():
        export_ply(
            means=params["means"].detach(), scales=params["scales"].exp().detach(),
            rotations=(params["quats"] / params["quats"].norm(dim=-1, keepdim=True).clamp_min(1e-9)).detach(),
            harmonics=rearrange(params["sh0"].detach(), "g n xyz -> g xyz n"),
            opacities=params["opacities"].detach(), path=Path(args.output_ply).expanduser(),
            shift_and_scale=False, save_sh_dc_only=True,
        )
    print(f"[distill] saved -> {args.output_ply}")

    if args.preview and "w2c_render" in cams:
        w2c_r = torch.from_numpy(cams["w2c_render"].astype(np.float32)).to(device)
        k_r = cams["intrinsics_vipe"] if "intrinsics_vipe" in cams else cams["intrinsics_da3"]
        k_r = torch.from_numpy(k_r.astype(np.float32)).to(device)
        if k_r.shape[0] != w2c_r.shape[0]:
            k_r = k_r[:1].repeat(w2c_r.shape[0], 1, 1)
        sky = torch.tensor([[0.53, 0.71, 0.86]], device=device)
        out = []
        with torch.no_grad():
            for i in range(w2c_r.shape[0]):
                c, _a, _i = rasterization(
                    means=params["means"],
                    quats=params["quats"] / params["quats"].norm(dim=-1, keepdim=True).clamp_min(1e-9),
                    scales=params["scales"].exp(), opacities=torch.sigmoid(params["opacities"]),
                    colors=params["sh0"], viewmats=w2c_r[i : i + 1], Ks=k_r[i : i + 1],
                    backgrounds=sky, render_mode="RGB", width=tw, height=th, packed=False, sh_degree=0,
                )
                out.append(c[0, ..., :3].clamp(0, 1).mul(255).byte().cpu().numpy())
        iio.imwrite(args.preview, np.stack(out), fps=16)
        print(f"[distill] preview -> {args.preview}")


if __name__ == "__main__":
    main()
