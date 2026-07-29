#!/bin/bash
#
# Create or update the Python environment used by Volleyball jobs on Grex.
#
# Inputs:
#   VOLLEYBALL_ENV_DIR        Optional environment location. Defaults to .venv.
#   VOLLEYBALL_PYTHON_MODULE  Optional Grex Python module. Defaults to python/3.11.
#
# Output:
#   A virtual environment containing all packages from requirements.txt.

set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
environment_dir="${VOLLEYBALL_ENV_DIR:-${project_root}/.venv}"
python_module="${VOLLEYBALL_PYTHON_MODULE:-python/3.11}"

cd "${project_root}"

module purge
module load "${python_module}"

if [[ ! -x "${environment_dir}/bin/python" ]]; then
    echo "Creating virtual environment: ${environment_dir}"
    virtualenv --no-download "${environment_dir}"
else
    echo "Using existing virtual environment: ${environment_dir}"
fi

source "${environment_dir}/bin/activate"

echo "Installing the CUDA 12.6 PyTorch build used by Grex V100 GPUs."
python -m pip install \
    torch==2.8.0 \
    torchvision==0.23.0 \
    --index-url https://download.pytorch.org/whl/cu126

echo "Installing the remaining project requirements."
python -m pip install -r requirements.txt

python - <<'PY'
import cv2
import numpy
import torch
import torchvision
import yaml

print("Environment verification succeeded.")
print(f"NumPy: {numpy.__version__}")
print(f"PyYAML: {yaml.__version__}")
print(f"OpenCV: {cv2.__version__}")
print(f"PyTorch: {torch.__version__}")
print(f"Torchvision: {torchvision.__version__}")
print(f"PyTorch CUDA build: {torch.version.cuda}")
print("CUDA is checked inside the GPU Slurm job, not on the login node.")
PY

echo "Environment ready: ${environment_dir}"
