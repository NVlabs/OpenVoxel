#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

set -euo pipefail

# Load Conda's shell integration so `conda activate` works when this file is
# executed as a script instead of sourced from an interactive shell.
if ! command -v conda >/dev/null 2>&1; then
  echo "Error: conda is not available on PATH." >&2
  exit 1
fi
CONDA_BASE="$(conda info --base)"
source "$CONDA_BASE/etc/profile.d/conda.sh"

# ============================================================
# 0. Define project paths
# ============================================================

export PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export WORKSPACE_ROOT="$(dirname "$PROJECT_ROOT")"
export SAM2_ROOT="$WORKSPACE_ROOT/sam2_repo"
export MAST3R_ROOT="${MAST3R_ROOT:-$PROJECT_ROOT/third_party/mast3r}"

cd "$PROJECT_ROOT"


# ============================================================
# 1. Remove the previous environment
# ============================================================

# conda deactivate 2>/dev/null || true
# conda env remove -n openvoxel -y


# ============================================================
# 2. Create a clean Python 3.10 environment
# ============================================================

conda create -n openvoxel python=3.10 pip -y
conda activate openvoxel


# ============================================================
# 3. Install CUDA 12.6 toolkit
# ============================================================

conda install -c nvidia cuda-toolkit=12.6 -y


# ============================================================
# 4. Install system runtime libraries for regular OpenCV
# ============================================================

conda install -c conda-forge \
  libgl \
  libglib \
  -y


# ============================================================
# 5. Configure CUDA for the Conda environment
# ============================================================

export CUDA_HOME="$CONDA_PREFIX"
export CUDACXX="$CONDA_PREFIX/bin/nvcc"
export PATH="$CONDA_PREFIX/bin:$PATH"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$CONDA_PREFIX/lib64:${LD_LIBRARY_PATH:-}"

# NVIDIA A100 uses compute capability 8.0
export TORCH_CUDA_ARCH_LIST="8.0"


# ============================================================
# 6. Persist CUDA configuration across Conda activations
# ============================================================

mkdir -p "$CONDA_PREFIX/etc/conda/activate.d"

cat > "$CONDA_PREFIX/etc/conda/activate.d/cuda.sh" <<'EOF'
export CUDA_HOME="$CONDA_PREFIX"
export CUDACXX="$CONDA_PREFIX/bin/nvcc"
export PATH="$CONDA_PREFIX/bin:$PATH"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$CONDA_PREFIX/lib64:${LD_LIBRARY_PATH:-}"
export TORCH_CUDA_ARCH_LIST="8.0"
EOF


# ============================================================
# 7. Install PyTorch 2.7.0 with CUDA 12.6
# ============================================================

python -m pip install \
  torch==2.7.0 \
  torchvision==0.22.0 \
  torchaudio==2.7.0 \
  --index-url https://download.pytorch.org/whl/cu126


# ============================================================
# 8. Install Python build tools
# ============================================================

python -m pip install -U \
  pip \
  setuptools \
  wheel \
  ninja \
  packaging


# ============================================================
# 9. Create a global constraints file
# ============================================================

cat > /tmp/openvoxel_constraints.txt <<'EOF'
numpy==1.26.4
opencv-python==4.11.0.86
transformers==5.15.0
huggingface-hub==1.27.0
gradio==6.22.0
gradio-client==2.6.0
EOF


# ============================================================
# 10. Install conflict-sensitive core packages
# ============================================================

python -m pip install \
  -c /tmp/openvoxel_constraints.txt \
  numpy==1.26.4 \
  opencv-python==4.11.0.86 \
  transformers==5.15.0 \
  huggingface-hub==1.27.0 \
  gradio==6.22.0

# ============================================================
# 11. Create a filtered project requirements file
# ============================================================

cd "$PROJECT_ROOT"

python - <<'PY'
from pathlib import Path
import re

source = Path("requirements.txt")
target = Path("/tmp/requirements_openvoxel_a100.txt")

if not source.is_file():
    raise FileNotFoundError(f"Requirements file not found: {source.resolve()}")

excluded_packages = re.compile(
    r"^\s*("
    r"torch|torchvision|torchaudio|"
    r"numpy|"
    r"opencv-python|opencv-python-headless|"
    r"opencv-contrib-python|opencv-contrib-python-headless|"
    r"faiss|faiss-cpu|faiss-gpu|faiss-gpu-cu12|"
    r"fused-ssim|fused_ssim|"
    r"transformers|"
    r"huggingface-hub|huggingface_hub|"
    r"gradio|gradio-client|gradio_client|"
    r"qwen-vl-utils|qwen_vl_utils"
    r")"
    r"(?=\s|[<>=!~@;]|$)",
    re.IGNORECASE,
)

kept = []
removed = []

for line in source.read_text().splitlines():
    stripped = line.strip()

    if not stripped or stripped.startswith("#"):
        kept.append(line)
        continue

    if "github.com/rahul-goel/fused-ssim" in stripped.lower():
        removed.append(line)
        continue

    if excluded_packages.match(stripped):
        removed.append(line)
        continue

    kept.append(line)

target.write_text("\n".join(kept) + "\n")

print(f"Filtered requirements written to: {target}")
print("\nRemoved entries:")
for item in removed:
    print(f"  {item}")
PY


# ============================================================
# 12. Install remaining project requirements with constraints
# ============================================================

python -m pip install \
  -c /tmp/openvoxel_constraints.txt \
  -r /tmp/requirements_openvoxel_a100.txt

# ============================================================
# 13. Re-assert pinned versions after project requirements
# ============================================================

python -m pip install \
  -c /tmp/openvoxel_constraints.txt \
  --upgrade-strategy only-if-needed \
  numpy==1.26.4 \
  opencv-python==4.11.0.86 \
  transformers==5.15.0 \
  huggingface-hub==1.27.0 \
  gradio==6.22.0


# ============================================================
# 14. Ensure that FAISS is not installed
# ============================================================

python -m pip uninstall -y \
  faiss \
  faiss-cpu \
  faiss-gpu \
  faiss-gpu-cu12 \
  2>/dev/null || true


# ============================================================
# 15. Install Qwen-VL utilities
# ============================================================

python -m pip install \
  -c /tmp/openvoxel_constraints.txt \
  qwen-vl-utils


# ============================================================
# 16. Install fused-ssim without build isolation
# ============================================================

export CUDA_HOME="$CONDA_PREFIX"
export CUDACXX="$CONDA_PREFIX/bin/nvcc"
export TORCH_CUDA_ARCH_LIST="8.0"

python -m pip install \
  -v \
  --no-build-isolation \
  'git+https://github.com/rahul-goel/fused-ssim.git@a7c48d6dd7ac6dc39a7958c7c4452e0b10418f38' \
  2>&1 | tee /tmp/fused_ssim_build.log


# ============================================================
# 17. Install the local CUDA extension
# ============================================================

cd "$PROJECT_ROOT"

rm -rf cuda/build
rm -rf cuda/dist
rm -rf cuda/*.egg-info

python -m pip install \
  -v \
  --no-build-isolation \
  -e cuda/ \
  2>&1 | tee /tmp/openvoxel_cuda_build.log


# ============================================================
# 18. Clone SAM 2 outside the SVRaster repository
# ============================================================

cd "$WORKSPACE_ROOT"

if [ ! -d "$SAM2_ROOT/.git" ]; then
  git clone https://github.com/facebookresearch/sam2.git "$SAM2_ROOT"
fi
git -C "$SAM2_ROOT" checkout 2b90b9f5ceec907a1c18123530e92e794ad901a4

cd "$SAM2_ROOT"


# ============================================================
# 19. Install SAM 2 without replacing existing dependencies
# ============================================================

export CUDA_HOME="$CONDA_PREFIX"
export CUDACXX="$CONDA_PREFIX/bin/nvcc"
export TORCH_CUDA_ARCH_LIST="8.0"

python -m pip install \
  -v \
  --no-build-isolation \
  --no-deps \
  -e . \
  2>&1 | tee /tmp/sam2_build.log


# ============================================================
# 20. Install SAM 2 runtime dependencies
# ============================================================

python -m pip install \
  -c /tmp/openvoxel_constraints.txt \
  hydra-core \
  iopath \
  omegaconf \
  portalocker \
  tqdm \
  pillow


# ============================================================
# 21. Download SAM 2 checkpoints
# ============================================================

cd "$SAM2_ROOT/checkpoints"

chmod +x download_ckpts.sh
./download_ckpts.sh


# ============================================================
# 22. Return to the project
# ============================================================

cd "$PROJECT_ROOT"

### bgremoval
### please refer to https://huggingface.co/briaai/RMBG-2.0


# ============================================================
# 23. Fetch the pinned MASt3R source used by the geometry profile
# ============================================================

mkdir -p "$(dirname "$MAST3R_ROOT")"
if [ ! -d "$MAST3R_ROOT/.git" ]; then
  git clone --recursive https://github.com/naver/mast3r.git "$MAST3R_ROOT"
  git -C "$MAST3R_ROOT" checkout f5209afc300cec36239a7ac992263f36847bbba0
  git -C "$MAST3R_ROOT" submodule update --init --recursive
fi

"$PROJECT_ROOT/scripts/install_dam_dependencies.sh"
