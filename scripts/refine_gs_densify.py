#!/usr/bin/env python3
"""3DGS refinement with densification (gsplat DefaultStrategy).

Extends the plain refiner: besides optimizing the feed-forward splat against the
frames, it clones/splits high-gradient Gaussians (3DGS adaptive density control)
to add detail in under-fit regions, and prunes low-opacity/oversized smear.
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
from gsplat.strategy import DefaultStrategy

from lyra_2._src.inference.vipe_da3_gs_recon import _load_gaussian_ply_to_gaussians


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input_ply", required=True)
    p.add_argument("--cameras_npz", required=True)
    p.add_argument("--video", required=True)
    p.add_argument("--output_ply", required=True)
    p.add_argument("--preview", default=None)
    p.add_argument("--iters", type=int, default=4000)
    p.add_argument("--downscale", type=float, default=1.0)
    p.add_argument("--init_prune_opacity", type=float, default=0.05)
    p.add_argument("--ssim_weight", type=float, default=0.2)
    p.add_argument("--grow_grad2d", type=float, default=3e-4)
    p.add_argument("--prune_opa", type=float, default=0.02)
    p.add_argument("--refine_start", type=int, default=300)
    p.add_argument("--refine_stop_frac", type=float, default=0.7)
    p.add_argument("--extra_images_dir", default=None,
                   help="Difix3D+ extra supervision: dir of diffusion-fixed view_*.png")
    p.add_argument("--extra_poses_npz", default=None, help="npz with w2c [M,4,4], K [M,3,3]")
    p.add_argument("--extra_prob", type=float, default=0.35,
                   help="probability of sampling an extra (fixed) view per step")
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def gaussian_window(ws: int, sigma: float, device):
    c = torch.arange(ws, device=device) - ws // 2
    g = torch.exp(-(c**2) / (2 * sigma**2))
    g = (g / g.sum()).unsqueeze(0)
    return (g.t() @ g).unsqueeze(0).unsqueeze(0)


def ssim(a, b, window):
    ch = a.shape[1]
    win = window.expand(ch, 1, window.shape[-2], window.shape[-1])
    pad = window.shape[-1] // 2
    mu1 = F.conv2d(a, win, padding=pad, groups=ch)
    mu2 = F.conv2d(b, win, padding=pad, groups=ch)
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
    bh, bw = base_hw
    th, tw = tgt_hw
    k2 = k.copy()
    k2[:, 0, :] *= tw / bw
    k2[:, 1, :] *= th / bh
    return k2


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
    ks = torch.from_numpy(scale_k(k, (base_h, base_w), (th, tw))).to(device)
    frames = load_frames(args.video, indices, (th, tw), device)
    n_views = frames.shape[0]
    print(f"[densify] {n_views} views at {th}x{tw}")

    # Optional Difix3D+ extra supervision (diffusion-fixed renders + their poses)
    extra_frames = extra_w2c = extra_ks = None
    n_extra = 0
    if args.extra_images_dir and args.extra_poses_npz:
        ep = np.load(args.extra_poses_npz)
        e_w2c = ep["w2c"].astype(np.float32)
        e_k = ep["K"].astype(np.float32)
        e_paths = sorted(Path(args.extra_images_dir).expanduser().glob("view_*.png"))
        e_imgs = []
        for q, pth in enumerate(e_paths):
            im = torch.from_numpy(iio.imread(pth)).to(device, torch.float32).permute(2, 0, 1) / 255.0
            if im.shape[-2:] != (th, tw):
                im = F.interpolate(im.unsqueeze(0), size=(th, tw), mode="bilinear", align_corners=False)[0]
            e_imgs.append(im)
        n_extra = min(len(e_imgs), e_w2c.shape[0])
        extra_frames = torch.stack(e_imgs[:n_extra])
        extra_w2c = torch.from_numpy(e_w2c[:n_extra]).to(device)
        extra_ks = torch.from_numpy(scale_k(e_k[:n_extra], (base_h, base_w), (th, tw))).to(device)
        print(f"[densify] extra Difix supervision views: {n_extra} (prob={args.extra_prob})")

    g = _load_gaussian_ply_to_gaussians(str(Path(args.input_ply).expanduser()), device=device)
    means = g.means[0]
    scales = g.scales[0]
    quats = g.rotations[0]
    opac = g.opacities[0].reshape(-1)
    sh0 = rearrange(g.harmonics[0], "g xyz n -> g n xyz").contiguous()  # [N,1,3]

    keep = opac > args.init_prune_opacity
    means, scales, quats, opac, sh0 = means[keep], scales[keep], quats[keep], opac[keep], sh0[keep]
    print(f"[densify] init after preprune: {means.shape[0]}")

    params = nn.ParameterDict({
        "means": nn.Parameter(means.contiguous()),
        "scales": nn.Parameter(scales.clamp_min(1e-9).log().contiguous()),
        "quats": nn.Parameter(quats.contiguous()),
        "opacities": nn.Parameter(inv_sigmoid(opac).contiguous()),
        "sh0": nn.Parameter(sh0.contiguous()),
    }).to(device)

    lrs = {"means": 2e-4, "scales": 5e-3, "quats": 1e-3, "opacities": 2e-2, "sh0": 2.5e-3}
    optimizers = {
        name: torch.optim.Adam([{"params": params[name], "lr": lrs[name], "name": name}], eps=1e-15)
        for name in params.keys()
    }

    scene_scale = float((params["means"].detach() - params["means"].detach().mean(0)).norm(dim=1).mean())
    strategy = DefaultStrategy(
        prune_opa=args.prune_opa,
        grow_grad2d=args.grow_grad2d,
        refine_start_iter=args.refine_start,
        refine_stop_iter=int(args.iters * args.refine_stop_frac),
        reset_every=args.iters + 1,  # skip opacity reset (avoid reintroducing haze)
        refine_every=100,
        verbose=False,
    )
    strategy.check_sanity(params, optimizers)
    state = strategy.initialize_state(scene_scale=scene_scale)

    window = gaussian_window(11, 1.5, device)
    bg = torch.zeros((1, 3), device=device)
    order, cursor = np.arange(n_views), 0

    for step in range(args.iters):
        use_extra = n_extra > 0 and np.random.rand() < args.extra_prob
        if use_extra:
            j = int(np.random.randint(n_extra))
            view_w2c, view_k, gt = extra_w2c[j : j + 1], extra_ks[j : j + 1], extra_frames[j : j + 1]
        else:
            if cursor == 0:
                np.random.shuffle(order)
            v = int(order[cursor]); cursor = (cursor + 1) % n_views
            view_w2c, view_k, gt = w2c[v : v + 1], ks[v : v + 1], frames[v : v + 1]

        colors, _alpha, info = rasterization(
            means=params["means"],
            quats=params["quats"] / params["quats"].norm(dim=-1, keepdim=True).clamp_min(1e-9),
            scales=params["scales"].exp(),
            opacities=torch.sigmoid(params["opacities"]),
            colors=params["sh0"],
            viewmats=view_w2c,
            Ks=view_k,
            backgrounds=bg,
            render_mode="RGB",
            width=tw,
            height=th,
            packed=False,
            absgrad=False,
            sh_degree=0,
        )
        strategy.step_pre_backward(params, optimizers, state, step, info)
        render = colors[0, ..., :3].permute(2, 0, 1).clamp(0, 1).unsqueeze(0)
        l1 = (render - gt).abs().mean()
        loss = (1 - args.ssim_weight) * l1 + args.ssim_weight * (1 - ssim(render, gt, window))
        loss.backward()
        for opt in optimizers.values():
            opt.step(); opt.zero_grad(set_to_none=True)
        strategy.step_post_backward(params, optimizers, state, step, info, packed=False)

        if (step + 1) % 500 == 0 or step == args.iters - 1:
            print(f"[densify] step={step+1} loss={loss.item():.4f} l1={l1.item():.4f} gaussians={params['means'].shape[0]}")

    import sys
    sys.path.append("/root/lyra/Lyra-2/lyra_2/_src/inference/depth_anything_3/src")
    from depth_anything_3.utils.gsply_helpers import export_ply

    with torch.no_grad():
        export_ply(
            means=params["means"].detach(),
            scales=params["scales"].exp().detach(),
            rotations=(params["quats"] / params["quats"].norm(dim=-1, keepdim=True).clamp_min(1e-9)).detach(),
            harmonics=rearrange(params["sh0"].detach(), "g n xyz -> g xyz n"),
            opacities=params["opacities"].detach(),
            path=Path(args.output_ply).expanduser(),
            shift_and_scale=False,
            save_sh_dc_only=True,
        )
    print(f"[densify] saved -> {args.output_ply} ({params['means'].shape[0]} gaussians)")

    if args.preview and "w2c_render" in cams:
        w2c_r = torch.from_numpy(cams["w2c_render"].astype(np.float32)).to(device)
        k_r = cams["intrinsics_vipe"] if "intrinsics_vipe" in cams else cams["intrinsics_da3"]
        k_r = scale_k(k_r.astype(np.float32), (base_h, base_w), (th, tw))
        k_r = torch.from_numpy(k_r).to(device)
        if k_r.shape[0] != w2c_r.shape[0]:
            k_r = k_r[:1].repeat(w2c_r.shape[0], 1, 1)
        sky = torch.tensor([[0.53, 0.71, 0.86]], device=device)
        out_frames = []
        with torch.no_grad():
            for i in range(w2c_r.shape[0]):
                c, _a, _i = rasterization(
                    means=params["means"],
                    quats=params["quats"] / params["quats"].norm(dim=-1, keepdim=True).clamp_min(1e-9),
                    scales=params["scales"].exp(),
                    opacities=torch.sigmoid(params["opacities"]),
                    colors=params["sh0"],
                    viewmats=w2c_r[i : i + 1],
                    Ks=k_r[i : i + 1],
                    backgrounds=sky,
                    render_mode="RGB",
                    width=tw, height=th, packed=False, sh_degree=0,
                )
                out_frames.append(c[0, ..., :3].clamp(0, 1).mul(255).byte().cpu().numpy())
        iio.imwrite(args.preview, np.stack(out_frames), fps=16)
        print(f"[densify] preview -> {args.preview}")


if __name__ == "__main__":
    main()
