#!/bin/bash
#
# Extract one Volleyball video's ResNet-50 features per Slurm array task.
# The same Python entry point and configuration contract are used locally.
#
# Optional:
#   VOLLEYBALL_PROJECT_ROOT  Defaults to the Slurm submission directory.
#   VOLLEYBALL_ENV_DIR       Defaults to <project root>/.venv.
#   VOLLEYBALL_PYTHON_MODULE Defaults to python/3.11.
#   VOLLEYBALL_CONFIG        Defaults to configs/data/grex_full.yaml.
#   VOLLEYBALL_DEVICE        Defaults to cuda.

#SBATCH --job-name=volleyball-features
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --gpus=1
#SBATCH --time=0-08:00:00
#SBATCH --array=0-54%10
#SBATCH --output=slurm/logs/%x-%A_%a.out

set -euo pipefail

project_root="${VOLLEYBALL_PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-}}"
python_module="${VOLLEYBALL_PYTHON_MODULE:-python/3.11}"
data_config="${VOLLEYBALL_CONFIG:-configs/data/grex_full.yaml}"
device="${VOLLEYBALL_DEVICE:-cuda}"
video_id="${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID must identify a video.}"

if [[ -z "${project_root}" ]]; then
    echo "Set VOLLEYBALL_PROJECT_ROOT or submit this job from the repository root." >&2
    exit 2
fi
environment_dir="${VOLLEYBALL_ENV_DIR:-${project_root}/.venv}"
python_executable="${environment_dir}/bin/python"

module purge
module load "${python_module}"

if [[ ! -x "${python_executable}" ]] && ! command -v "${python_executable}" >/dev/null 2>&1; then
    echo "Grex environment is unavailable: ${python_executable}" >&2
    echo "Create it first with: bash slurm/setup_environment.sh" >&2
    exit 2
fi

cd "${project_root}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-6}"
export PYTHONUNBUFFERED=1

if [[ ! -d "data/raw/videos" ]]; then
    echo "Full Grex frames were not found under ${project_root}/data/raw/videos." >&2
    exit 2
fi
if [[ ! -d "data/raw/volleyball_tracking_annotation" ]]; then
    echo "Tracking annotations were not found under ${project_root}/data/raw." >&2
    exit 2
fi

echo "Starting video ${video_id} on $(hostname) at $(date)"
echo "Project root: ${project_root}"
echo "Data config: ${data_config}"
echo "Python module: ${python_module}"
echo "Python: ${python_executable}"
if [[ "${device}" == cuda* ]] && command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi
fi

if [[ "${device}" == cuda* ]]; then
    "${python_executable}" - <<'PY'
import torch

if not torch.cuda.is_available():
    raise RuntimeError("PyTorch cannot access the GPU assigned to this Slurm job.")

device_name = torch.cuda.get_device_name(0)
device_capability = torch.cuda.get_device_capability(0)
required_architecture = f"sm_{device_capability[0]}{device_capability[1]}"
supported_architectures = torch.cuda.get_arch_list()

if required_architecture not in supported_architectures:
    raise RuntimeError(
        f"PyTorch {torch.__version__} does not support {device_name} "
        f"({required_architecture}). Built architectures: {supported_architectures}"
    )

# Launch one CUDA kernel so incompatible runtime builds fail before extraction.
torch.ones(1, device="cuda").square()

print(f"PyTorch: {torch.__version__}")
print(f"PyTorch CUDA build: {torch.version.cuda}")
print(f"GPU compatibility check passed: {device_name} ({required_architecture})")
PY
fi

"${python_executable}" scripts/extract_features.py \
    --config "${data_config}" \
    --video-id "${video_id}" \
    --device "${device}" \
    "$@"

echo "Finished video ${video_id} at $(date)"
