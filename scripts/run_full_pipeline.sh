#!/usr/bin/env bash
# Full auto-tuned refinement pipeline on top of a densify-refined splat:
#   audit -> Difix3D+ (render/fix/distill) -> audit -> alpha-hole completion
#   with depth-consistent injection -> final audit.
# All weak/hole view selection is driven by the per-view coverage audit, so no
# per-scene manual view picking is needed.
set -eo pipefail

MAMBA=/root/miniforge3/bin/mamba
HERE=/root/lyra/Lyra-2
cd "$HERE"

BASE_PLY="${BASE_PLY:?set BASE_PLY (densify-refined splat)}"
CAMERAS="${CAMERAS:?set CAMERAS (cameras.npz)}"
VIDEO="${VIDEO:?set VIDEO (orbit video mp4)}"
WORK="${WORK:?set WORK (output dir)}"
FLUX_PROMPT="${FLUX_PROMPT:-A sharp, clean, photorealistic photograph. Remove blur, noise, smearing and reconstruction artifacts while keeping the same scene, geometry, colors and layout.}"
export HF_TOKEN="${HF_TOKEN:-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}"
export HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"

mkdir -p "$WORK"

echo "==> [1/9] audit densify base"
$MAMBA run -n lyra2 python audit_gs_coverage.py \
  --input_ply "$BASE_PLY" --cameras_npz "$CAMERAS" \
  --output_dir "$WORK/audit_base"

echo "==> [2/9] difix: render weak/novel target views"
$MAMBA run -n lyra2 python difix_render_targets.py \
  --input_ply "$BASE_PLY" --cameras_npz "$CAMERAS" \
  --audit_metrics "$WORK/audit_base/metrics.json" \
  --output_dir "$WORK/difix" --num_weak 6

echo "==> [3/9] difix: FLUX.2 fix the rendered targets"
$MAMBA run -n flux2_cleanup python flux2_batch_cleanup.py \
  --input_dir "$WORK/difix/input_views" \
  --output_dir "$WORK/difix/fixed" \
  --prompt "$FLUX_PROMPT"

echo "==> [4/9] difix: distill fixed views back into the splat"
$MAMBA run -n lyra2 python refine_gs_densify.py \
  --input_ply "$BASE_PLY" --cameras_npz "$CAMERAS" --video "$VIDEO" \
  --output_ply "$WORK/difix.ply" --preview "$WORK/difix_preview.mp4" \
  --iters 4000 \
  --extra_images_dir "$WORK/difix/fixed" \
  --extra_poses_npz "$WORK/difix/target_poses.npz" \
  --extra_prob 0.35

echo "==> [5/9] audit difix splat (to pick true holes)"
$MAMBA run -n lyra2 python audit_gs_coverage.py \
  --input_ply "$WORK/difix.ply" --cameras_npz "$CAMERAS" \
  --output_dir "$WORK/audit_difix"

echo "==> [6/9] holefill: render worst-hole views (rgb+alpha+depth)"
$MAMBA run -n lyra2 python holefill_render_targets.py \
  --input_ply "$WORK/difix.ply" --cameras_npz "$CAMERAS" \
  --audit_metrics "$WORK/audit_difix/metrics.json" \
  --output_dir "$WORK/holefill" --num_views 6

echo "==> [7/9] holefill: FLUX.2 hallucinate content in holes"
$MAMBA run -n flux2_cleanup python flux2_batch_cleanup.py \
  --input_dir "$WORK/holefill/rgb" \
  --output_dir "$WORK/holefill/filled" \
  --prompt "$FLUX_PROMPT"

echo "==> [8/9] holefill: depth-consistent multi-view-verified injection"
$MAMBA run -n lyra2 python holefill_distill_dc.py \
  --input_ply "$WORK/difix.ply" --cameras_npz "$CAMERAS" --video "$VIDEO" \
  --holefill_dir "$WORK/holefill" --filled_dir "$WORK/holefill/filled" \
  --output_ply "$WORK/final.ply" --preview "$WORK/final_preview.mp4" \
  --iters 1500

echo "==> [9/9] audit final splat"
$MAMBA run -n lyra2 python audit_gs_coverage.py \
  --input_ply "$WORK/final.ply" --cameras_npz "$CAMERAS" \
  --output_dir "$WORK/audit_final"

echo "==> DONE"
echo "base   audit : $WORK/audit_base/metrics.json"
echo "difix  splat : $WORK/difix.ply  ($WORK/difix_preview.mp4)"
echo "difix  audit : $WORK/audit_difix/metrics.json"
echo "final  splat : $WORK/final.ply  ($WORK/final_preview.mp4)"
echo "final  audit : $WORK/audit_final/metrics.json"
