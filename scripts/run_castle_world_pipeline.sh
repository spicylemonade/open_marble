#!/usr/bin/env bash
set -eo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_NAME="${ENV_NAME:-lyra2}"
INPUT_IMAGE="${INPUT_IMAGE:-/root/medieval-castle-with.jpg}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$ROOT_DIR/outputs/castle_orbit_world}"
PROMPT="${PROMPT:-A frontal photograph of a medieval stone castle with round towers, crenellations, a central arched gate, a wooden footbridge over a moat, water surrounding the castle, greenery, and a blue sky. As the camera moves around, preserve the same medieval castle with plausible stone side walls, rear towers, moat, paths, vegetation, and sky.}"
USE_DMD="${LYRA_USE_DMD:-1}"
NUM_FRAMES="${ORBIT_NUM_FRAMES:-241}"
TRAJECTORY_PATH="${TRAJECTORY_PATH:-$OUTPUT_ROOT/trajectories/castle_orbit_${NUM_FRAMES}.npz}"
MESH_MAX_POINTS="${MESH_MAX_POINTS:-100000}"
MESH_POISSON_DEPTH="${MESH_POISSON_DEPTH:-6}"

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
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$ROOT_DIR"

cd "$ROOT_DIR"
mkdir -p "$OUTPUT_ROOT"

python "$ROOT_DIR/create_orbit_world_trajectory.py" \
  --output "$TRAJECTORY_PATH" \
  --num_frames "$NUM_FRAMES" \
  --target_depth "${ORBIT_TARGET_DEPTH:-4.0}" \
  --radius "${ORBIT_RADIUS:-4.0}" \
  --height "${ORBIT_HEIGHT:-0.0}" \
  --loops "${ORBIT_LOOPS:-1.0}" \
  --fov_degrees "${ORBIT_FOV_DEGREES:-55.0}"

stem="$(basename "$INPUT_IMAGE")"
stem="${stem%.*}"
video_path="$OUTPUT_ROOT/$stem.mp4"
recon_dir="$OUTPUT_ROOT/${stem}_gs_ours"
mesh_dir="$OUTPUT_ROOT/meshes/$stem"

video_flags=()
if [[ "$USE_DMD" == "1" ]]; then
  video_flags+=(--use_dmd)
fi

if [[ -f "$video_path" ]]; then
  echo "Using existing generated orbit video: $video_path"
else
  python -m lyra_2._src.inference.lyra2_custom_traj_inference \
    --input_image_path "$INPUT_IMAGE" \
    --trajectory_path "$TRAJECTORY_PATH" \
    --prompt "$PROMPT" \
    --experiment lyra2 \
    --checkpoint_dir checkpoints/model \
    --output_path "$OUTPUT_ROOT" \
    --num_frames "$NUM_FRAMES" \
    --pose_scale 1.0 \
    --da3_model_path_custom checkpoints/recon/model.pt \
    "${video_flags[@]}"
fi

python -m lyra_2._src.inference.vipe_da3_gs_recon \
  --input_video_path "$video_path" \
  --output_dir "$recon_dir" \
  --da3_max_frames "${DA3_MAX_FRAMES:-192}" \
  --force

python "$ROOT_DIR/export_gaussian_to_mesh.py" \
  --input_ply "$recon_dir/reconstructed_scene.ply" \
  --output_dir "$mesh_dir" \
  --max_points "$MESH_MAX_POINTS" \
  --poisson_depth "$MESH_POISSON_DEPTH"

echo "Orbit video: $video_path"
echo "Gaussian PLY: $recon_dir/reconstructed_scene.ply"
echo "GS preview: $recon_dir/gs_trajectory.mp4"
echo "Mesh PLY: $mesh_dir/scene_mesh.ply"
echo "Mesh OBJ: $mesh_dir/scene_mesh.obj"
