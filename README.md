# One photo to an explorable, sharpened 3D world

Turn a single photograph into an explorable 3D Gaussian-splat world, then fight
the haze, smear, and holes with per-scene optimization, adaptive densification,
a Difix3D+ style render/fix/distill loop (FLUX.2), and a depth-consistent,
multi-view-verified hole-filling rule.

The full write-up, with figures, videos, and ablations (including a null
result), is published at **https://spicylemonade.github.io/open_marble/**
(source in [`docs/`](docs/)).

## Pipeline

```
single image
   -> Lyra 2.0           camera-controlled orbit video + per-frame poses
   -> VIPE + Depth-Anything-3   feed-forward 3D Gaussian reconstruction
   -> coverage audit     per-view alpha-hole % + Laplacian sharpness
   -> 3DGS optimization  L1 + D-SSIM vs frames, anti-bloat prune
   -> densification      gsplat DefaultStrategy clone/split + prune
   -> Difix3D+           render weak views -> FLUX.2 fix -> distill back
   -> hole-fill          alpha-hole completion w/ depth-consistent injection
   -> refined splat (.ply) + flythrough (.mp4) + mesh (.obj)
```

## Layout

- `scripts/` - all of the refinement, audit, generative, and export code.
- `docs/` - the static write-up, served via GitHub Pages.

> The Python scripts import `lyra_2._src...`, so they must run from inside a
> checkout of NVIDIA's [Lyra](https://github.com/nv-tlabs/lyra) repo. Copy or
> symlink `scripts/*` into your `Lyra-2/` directory before running.

## Setup

1. Clone NVIDIA Lyra and download its checkpoints (Lyra 2.0 + Depth-Anything-3)
   per their instructions. These are large and are intentionally **not** stored
   here (`checkpoints/` is gitignored).
2. Create the conda envs used by the scripts:
   - `lyra2` - the 3D stack (PyTorch/CUDA 12.8, gsplat, open3d, the Lyra deps).
   - `flux2_cleanup` - diffusers + FLUX.2 for the generative steps.
3. Drop the scripts into your `Lyra-2/` checkout.

## Run

Generate an orbital world from one image (Lyra orbit video + reconstruction +
mesh export):

```bash
INPUT_IMAGE=/path/to/photo.jpg \
OUTPUT_ROOT=outputs/my_world \
PROMPT="..." \
bash scripts/run_castle_world_pipeline.sh
```

Run the full auto-tuned refinement on a densify-refined splat (audit-driven, no
per-scene hand tuning):

```bash
BASE_PLY=outputs/my_refine/refined.ply \
CAMERAS=outputs/my_world/<img>_gs_ours/cameras.npz \
VIDEO=outputs/my_world/<img>.mp4 \
WORK=outputs/my_full \
FLUX_PROMPT="A sharp, clean, photorealistic photo. Remove blur, noise and artifacts; keep the same scene." \
HF_TOKEN=hf_xxx \
bash scripts/run_full_pipeline.sh
```

## Key scripts

| script | role |
|---|---|
| `create_orbit_world_trajectory.py` | circular orbit camera path with continuous yaw |
| `run_castle_world_pipeline.sh` | Lyra orbit generation, VIPE/DA3 reconstruction, mesh |
| `audit_gs_coverage.py` | per-view alpha-hole + Laplacian sharpness audit, heatmaps |
| `refine_gs_3dgs.py` | per-scene 3DGS optimization (L1+D-SSIM, anti-bloat prune) |
| `refine_gs_densify.py` | adds gsplat densification + optional Difix supervision |
| `difix_render_targets.py` | render weak/novel poses for diffusion fixing |
| `flux2_batch_cleanup.py` | FLUX.2 image-to-image fix of rendered views |
| `gs_uncertainty.py` | inverse-rendered per-Gaussian uncertainty (null-result experiment) |
| `holefill_render_targets.py` | render RGB+alpha+depth at worst-hole views |
| `holefill_distill_dc.py` | depth-consistent multi-view-verified hole injection |
| `export_gaussian_to_mesh.py` | Gaussian PLY -> point cloud + Poisson mesh |
| `run_full_pipeline.sh` | the whole audit-driven refinement chain end to end |

## Notes

- 3D outputs (`.ply`, `.obj`) and generated `outputs/` are regenerable and are
  not committed. Share final artifacts via a GitHub Release or Hugging Face if
  you want them alongside the code.
- This is an engineering build log, not a peer-reviewed result. Methods
  referenced: 3D Gaussian Splatting (Kerbl 2023), Mip-Splatting (Yu 2024),
  Difix3D+ (NVIDIA 2025), NVIDIA Lyra 2.0, Depth-Anything-3, FLUX.2.
