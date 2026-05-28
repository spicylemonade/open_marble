#!/usr/bin/env bash
set -eo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONDA_BIN="${CONDA_BIN:-/root/miniforge3/bin/conda}"
ENV_NAME="${ENV_NAME:-lyra2}"
INPUT_IMAGE="${INPUT_IMAGE:-/root/medieval-castle-with.jpg}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$ROOT_DIR/outputs/castle_lyra2}"
PROMPT="${PROMPT:-A frontal photograph of a medieval stone castle with round towers, crenellations, a central arched gate, a wooden footbridge over a moat, water surrounding the castle, greenery, and a blue sky.}"
USE_DMD="${LYRA_USE_DMD:-1}"

if [[ ! -f "$INPUT_IMAGE" ]]; then
  echo "Input image not found: $INPUT_IMAGE" >&2
  exit 1
fi

source "$(/root/miniforge3/bin/conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENV_NAME"
set -u

export CUDA_HOME="$CONDA_PREFIX"
SITE="$CONDA_PREFIX/lib/python3.10/site-packages"
export CPATH="$CUDA_HOME/include:$SITE/nvidia/nvtx/include:$SITE/nvidia/cudnn/include:$SITE/nvidia/nccl/include:${CPATH:-}"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$SITE/torch/lib:$SITE/nvidia/cuda_runtime/lib:$SITE/nvidia/cudnn/lib:$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export CC="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-gcc"
export CXX="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$ROOT_DIR"

cd "$ROOT_DIR"
mkdir -p "$OUTPUT_ROOT"

stem="$(basename "$INPUT_IMAGE")"
stem="${stem%.*}"
video_path="$OUTPUT_ROOT/videos/$stem.mp4"

video_flags=()
if [[ "$USE_DMD" == "1" ]]; then
  video_flags+=(--use_dmd)
fi

if [[ -f "$video_path" ]]; then
  echo "Using existing generated video: $video_path"
else
  python -m lyra_2._src.inference.lyra2_zoomgs_inference \
    --input_image_path "$INPUT_IMAGE" \
    --prompt "$PROMPT" \
    --experiment lyra2 \
    --checkpoint_dir checkpoints/model \
    --output_path "$OUTPUT_ROOT" \
    --num_frames_zoom_in "${NUM_FRAMES_ZOOM_IN:-81}" \
    --num_frames_zoom_out "${NUM_FRAMES_ZOOM_OUT:-81}" \
    --zoom_in_strength "${ZOOM_IN_STRENGTH:-0.5}" \
    --zoom_out_strength "${ZOOM_OUT_STRENGTH:-1.2}" \
    "${video_flags[@]}"
fi

recon_dir="$OUTPUT_ROOT/${stem}_gs_ours"
mesh_dir="$OUTPUT_ROOT/meshes/$stem"

python -m lyra_2._src.inference.vipe_da3_gs_recon \
  --input_video_path "$video_path" \
  --output_dir "$recon_dir" \
  --force

python "$ROOT_DIR/export_gaussian_to_mesh.py" \
  --input_ply "$recon_dir/reconstructed_scene.ply" \
  --output_dir "$mesh_dir" \
  --max_points "${MESH_MAX_POINTS:-100000}" \
  --poisson_depth "${MESH_POISSON_DEPTH:-6}"

echo "Video: $video_path"
echo "Gaussian PLY: $recon_dir/reconstructed_scene.ply"
echo "Mesh PLY: $mesh_dir/scene_mesh.ply"
echo "Mesh OBJ: $mesh_dir/scene_mesh.obj"
