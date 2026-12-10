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

# OpenVoxel installation/migration for NVIDIA H100 (compute capability 9.0).
#
# This installer intentionally uses non-editable wheels for CUDA extensions.
# That lets openvoxel_h100 coexist with an A100 environment without replacing
# the A100 binaries stored in the source checkouts.
#
# By default, an existing `openvoxel` environment is cloned first. Set
# OPENVOXEL_SOURCE_ENV="" to force creation of a clean Python environment.

if ! command -v conda >/dev/null 2>&1; then
  echo "Error: conda is not available on PATH." >&2
  exit 1
fi

CONDA_BASE="$(conda info --base)"
source "$CONDA_BASE/etc/profile.d/conda.sh"

export PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export WORKSPACE_ROOT="$(dirname "$PROJECT_ROOT")"
export SAM2_ROOT="${SAM2_ROOT:-$WORKSPACE_ROOT/sam2_repo_h100}"
export OPENVOXEL_ENV_NAME="${OPENVOXEL_ENV_NAME:-openvoxel_h100}"
export OPENVOXEL_SOURCE_ENV="${OPENVOXEL_SOURCE_ENV-openvoxel}"
export TORCH_CUDA_ARCH_LIST="9.0+PTX"
export MAST3R_ROOT="${MAST3R_ROOT:-$PROJECT_ROOT/third_party/mast3r}"

cd "$PROJECT_ROOT"

# ============================================================
# 1. Clone the A100 environment, or create a clean environment
# ============================================================

if conda env list | awk '{print $1}' | grep -Fxq "$OPENVOXEL_ENV_NAME"; then
  echo "Error: conda environment '$OPENVOXEL_ENV_NAME' already exists." >&2
  echo "Remove or rename it explicitly before running this clean installer." >&2
  exit 1
fi

if [ -n "$OPENVOXEL_SOURCE_ENV" ] \
  && conda env list | awk '{print $1}' | grep -Fxq "$OPENVOXEL_SOURCE_ENV"; then
  echo "Cloning '$OPENVOXEL_SOURCE_ENV' to '$OPENVOXEL_ENV_NAME'..."
  conda create -n "$OPENVOXEL_ENV_NAME" --clone "$OPENVOXEL_SOURCE_ENV" -y
else
  if [ -n "$OPENVOXEL_SOURCE_ENV" ]; then
    echo "Source environment '$OPENVOXEL_SOURCE_ENV' was not found."
  fi
  echo "Creating a clean Python 3.10 environment..."
  conda create -n "$OPENVOXEL_ENV_NAME" python=3.10 pip -y
fi
# Conda compiler hooks read unset backup variables during activation and after installs.
set +u
conda activate "$OPENVOXEL_ENV_NAME"

# ============================================================
# 2. Install CUDA 12.6 and OpenCV runtime libraries
# ============================================================

conda install -c nvidia cuda-toolkit=12.6 -y
conda install -c conda-forge libgl libglib -y
set -u

# Conda's CUDA headers/libraries are under targets/x86_64-linux.
export CUDA_HOME="$CONDA_PREFIX"
export CUDACXX="$CONDA_PREFIX/bin/nvcc"
export PATH="$CONDA_PREFIX/bin:$PATH"
export CPATH="$CONDA_PREFIX/targets/x86_64-linux/include${CPATH:+:$CPATH}"
export LIBRARY_PATH="$CONDA_PREFIX/targets/x86_64-linux/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
export LD_LIBRARY_PATH="$CONDA_PREFIX/targets/x86_64-linux/lib:$CONDA_PREFIX/lib:$CONDA_PREFIX/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MAX_JOBS="${MAX_JOBS:-4}"

# Persist the H100 build/runtime configuration.
mkdir -p "$CONDA_PREFIX/etc/conda/activate.d"
cat > "$CONDA_PREFIX/etc/conda/activate.d/openvoxel_h100_cuda.sh" <<'EOF'
export CUDA_HOME="$CONDA_PREFIX"
export CUDACXX="$CONDA_PREFIX/bin/nvcc"
export PATH="$CONDA_PREFIX/bin:$PATH"
export CPATH="$CONDA_PREFIX/targets/x86_64-linux/include${CPATH:+:$CPATH}"
export LIBRARY_PATH="$CONDA_PREFIX/targets/x86_64-linux/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
export LD_LIBRARY_PATH="$CONDA_PREFIX/targets/x86_64-linux/lib:$CONDA_PREFIX/lib:$CONDA_PREFIX/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TORCH_CUDA_ARCH_LIST="9.0+PTX"
# Launchers use this to avoid putting the repository's A100 cuda/ binary
# ahead of the isolated H100 wheel on PYTHONPATH.
export OPENVOXEL_USE_INSTALLED_CUDA=1
EOF

# ============================================================
# 3. Install PyTorch and build tools
# ============================================================

python -m pip install \
  torch==2.7.0 \
  torchvision==0.22.0 \
  torchaudio==2.7.0 \
  --index-url https://download.pytorch.org/whl/cu126

python -m pip install -U pip setuptools wheel ninja packaging

# ============================================================
# 4. Install constrained Python dependencies
# ============================================================

CONSTRAINTS_FILE="/tmp/openvoxel_h100_constraints.txt"
FILTERED_REQUIREMENTS="/tmp/requirements_openvoxel_h100.txt"

cat > "$CONSTRAINTS_FILE" <<'EOF'
numpy==1.26.4
opencv-python==4.11.0.86
transformers==5.15.0
huggingface-hub==1.27.0
gradio==6.22.0
gradio-client==2.6.0
EOF

python -m pip install \
  -c "$CONSTRAINTS_FILE" \
  numpy==1.26.4 \
  opencv-python==4.11.0.86 \
  transformers==5.15.0 \
  huggingface-hub==1.27.0 \
  gradio==6.22.0

python - <<'PY'
from pathlib import Path
import re

source = Path("requirements.txt")
target = Path("/tmp/requirements_openvoxel_h100.txt")
if not source.is_file():
    raise FileNotFoundError(f"Requirements file not found: {source.resolve()}")

excluded = re.compile(
    r"^\s*("
    r"torch|torchvision|torchaudio|numpy|"
    r"opencv-python|opencv-python-headless|"
    r"opencv-contrib-python|opencv-contrib-python-headless|"
    r"faiss|faiss-cpu|faiss-gpu|faiss-gpu-cu12|"
    r"fused-ssim|fused_ssim|transformers|"
    r"huggingface-hub|huggingface_hub|"
    r"gradio|gradio-client|gradio_client|"
    r"qwen-vl-utils|qwen_vl_utils"
    r")(?=\s|[<>=!~@;]|$)",
    re.IGNORECASE,
)

kept = []
for line in source.read_text().splitlines():
    stripped = line.strip()
    if (
        stripped
        and not stripped.startswith("#")
        and (
            "github.com/rahul-goel/fused-ssim" in stripped.lower()
            or excluded.match(stripped)
        )
    ):
        continue
    kept.append(line)
target.write_text("\n".join(kept) + "\n")
print(f"Filtered requirements written to {target}")
PY

python -m pip install \
  -c "$CONSTRAINTS_FILE" \
  -r "$FILTERED_REQUIREMENTS"

python -m pip install \
  -c "$CONSTRAINTS_FILE" \
  --upgrade-strategy only-if-needed \
  numpy==1.26.4 \
  opencv-python==4.11.0.86 \
  transformers==5.15.0 \
  huggingface-hub==1.27.0 \
  gradio==6.22.0

python -m pip uninstall -y \
  faiss faiss-cpu faiss-gpu faiss-gpu-cu12 \
  2>/dev/null || true

python -m pip install -c "$CONSTRAINTS_FILE" qwen-vl-utils

# A cloned source environment may contain this former transitive dependency.
# OpenVoxel PLY I/O uses Open3D instead.
python -m pip uninstall -y plyfile

# MASt3R geometry-prior dependency.
python -m pip install \
  -c "$CONSTRAINTS_FILE" \
  roma==1.5.6

mkdir -p "$PROJECT_ROOT/third_party"
if [ ! -d "$MAST3R_ROOT/.git" ]; then
  git clone --recursive https://github.com/naver/mast3r.git "$MAST3R_ROOT"
  git -C "$MAST3R_ROOT" checkout f5209afc300cec36239a7ac992263f36847bbba0
  git -C "$MAST3R_ROOT" submodule update --init --recursive
fi

# ============================================================
# 5. Build fused-SSIM for H100
# ============================================================

TORCH_CUDA_ARCH_LIST="9.0+PTX" \
python -m pip install \
  -v \
  --no-build-isolation \
  'git+https://github.com/rahul-goel/fused-ssim.git@a7c48d6dd7ac6dc39a7958c7c4452e0b10418f38' \
  2>&1 | tee /tmp/fused_ssim_h100_build.log

# ============================================================
# 6. Build an isolated H100 SVRaster wheel
# ============================================================

SVRASTER_BUILD_ROOT="$(mktemp -d /tmp/openvoxel_h100_svraster.XXXXXX)"
mkdir -p "$SVRASTER_BUILD_ROOT/wheels"
rsync -a "$PROJECT_ROOT/cuda/" "$SVRASTER_BUILD_ROOT/cuda/"

TORCH_CUDA_ARCH_LIST="9.0+PTX" \
python -m pip wheel \
  --no-build-isolation \
  --no-deps \
  "$SVRASTER_BUILD_ROOT/cuda" \
  -w "$SVRASTER_BUILD_ROOT/wheels"

SVRASTER_WHEEL="$(find "$SVRASTER_BUILD_ROOT/wheels" -maxdepth 1 -type f -name 'svraster_cuda-*.whl' -print -quit)"
test -n "$SVRASTER_WHEEL"
python -m pip install --force-reinstall --no-deps "$SVRASTER_WHEEL"

# ============================================================
# 7. Clone, build, and install an isolated H100 SAM2 wheel
# ============================================================

cd "$WORKSPACE_ROOT"
if [ ! -d "$SAM2_ROOT/.git" ]; then
  git clone https://github.com/facebookresearch/sam2.git "$SAM2_ROOT"
fi
git -C "$SAM2_ROOT" checkout 2b90b9f5ceec907a1c18123530e92e794ad901a4

python -m pip install \
  -c "$CONSTRAINTS_FILE" \
  hydra-core iopath omegaconf portalocker tqdm pillow

cd "$SAM2_ROOT/checkpoints"
chmod +x download_ckpts.sh
./download_ckpts.sh

SAM2_BUILD_ROOT="$(mktemp -d /tmp/openvoxel_h100_sam2.XXXXXX)"
rsync -a --exclude '_C.so' "$SAM2_ROOT/sam2" "$SAM2_BUILD_ROOT/"
cp \
  "$SAM2_ROOT/setup.py" \
  "$SAM2_ROOT/pyproject.toml" \
  "$SAM2_ROOT/README.md" \
  "$SAM2_ROOT/LICENSE" \
  "$SAM2_ROOT/MANIFEST.in" \
  "$SAM2_BUILD_ROOT/"
mkdir -p "$SAM2_BUILD_ROOT/wheels"

SAM2_BUILD_CUDA=1 \
SAM2_BUILD_ALLOW_ERRORS=0 \
TORCH_CUDA_ARCH_LIST="9.0+PTX" \
python -m pip wheel \
  --no-build-isolation \
  --no-deps \
  "$SAM2_BUILD_ROOT" \
  -w "$SAM2_BUILD_ROOT/wheels"

SAM2_WHEEL="$(find "$SAM2_BUILD_ROOT/wheels" -maxdepth 1 -type f -name 'sam_2-*.whl' -print -quit)"
test -n "$SAM2_WHEEL"
python -m pip uninstall -y SAM-2 2>/dev/null || true
python -m pip install --no-deps "$SAM2_WHEEL"

# Existing OpenVoxel scripts locate checkpoints one directory above the
# installed sam2 package, so expose the downloaded checkpoint directory there.
SITE_PACKAGES="$(python -c 'import site; print(site.getsitepackages()[0])')"
if [ ! -e "$SITE_PACKAGES/checkpoints" ]; then
  ln -s "$SAM2_ROOT/checkpoints" "$SITE_PACKAGES/checkpoints"
fi

# ============================================================
# 8. Validate the H100 installation
# ============================================================

cd "$PROJECT_ROOT"
CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1 python - <<'PY'
from pathlib import Path
import importlib.util
import torch
import svraster_cuda._C as svraster_ext
import sam2
import sam2._C as sam2_ext
from fused_ssim import fused_ssim

assert torch.cuda.is_available()
assert torch.cuda.get_device_capability(0) == (9, 0)
assert "sm_90" in torch.cuda.get_arch_list()
assert importlib.util.find_spec("plyfile") is None

a = torch.rand(1, 3, 64, 64, device="cuda", requires_grad=True)
b = torch.rand_like(a)
value = fused_ssim(a, b, padding="valid", train=True)
value.backward()
torch.cuda.synchronize()

sam2_root = Path(sam2.__file__).resolve().parent.parent
checkpoint = sam2_root / "checkpoints" / "sam2.1_hiera_large.pt"
assert checkpoint.is_file(), checkpoint

print("GPU:", torch.cuda.get_device_name(0))
print("SVRaster extension:", svraster_ext.__file__)
print("SAM2 extension:", sam2_ext.__file__)
print("SAM2 checkpoint:", checkpoint)
print("fused-SSIM forward/backward: OK")
print("openvoxel_h100 installation: OK")
PY

"$PROJECT_ROOT/scripts/install_dam_dependencies.sh"
python -m pip check

cat <<EOF

H100 installation complete.

Activate with:
  conda activate $OPENVOXEL_ENV_NAME

Use one GPU:
  export CUDA_VISIBLE_DEVICES=0

Do not manually prepend '$PROJECT_ROOT/cuda' to PYTHONPATH in this environment.
The H100 SVRaster wheel installed in site-packages must take precedence over
the repository's A100 binary.
EOF
