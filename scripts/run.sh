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

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
if [[ "${OPENVOXEL_USE_INSTALLED_CUDA:-0}" == "1" ]]; then
    export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
else
    export PYTHONPATH="$PROJECT_ROOT/cuda:$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
fi

MAST3R_REPO_PATH="${MAST3R_REPO_PATH:-$PROJECT_ROOT/third_party/mast3r}"
SVRASTER_OUTPUT_ROOT="${SVRASTER_OUTPUT_ROOT:-$PROJECT_ROOT/outputs/lerf}"
GEOMETRY_PROFILE="${GEOMETRY_PROFILE:-$PROJECT_ROOT/cfg/geometry/geosvr_ref_lerf.yaml}"
CFG_ARGS=()
if [[ -n "$GEOMETRY_PROFILE" ]]; then
    CFG_ARGS+=(--cfg_files "$GEOMETRY_PROFILE")
fi
if [[ "${OPENVOXEL_ENABLE_DA3:-0}" == "1" ]]; then
    DA3_REPO_PATH="${DA3_REPO_PATH:-$PROJECT_ROOT/third_party/depth-anything-3}"
    if [[ ! -d "$DA3_REPO_PATH/src/depth_anything_3" ]]; then
        echo "Error: optional DA3 source was not found at $DA3_REPO_PATH." >&2
        echo "Follow the user-managed DA3 setup instructions in README.md." >&2
        exit 1
    fi
    DA3_MODEL_PATH="${DA3_MODEL_PATH:-}"
    if [[ -z "$DA3_MODEL_PATH" || ! -f "$DA3_MODEL_PATH/config.json" || ! -f "$DA3_MODEL_PATH/model.safetensors" ]]; then
        echo "Error: set DA3_MODEL_PATH to a local DA3 snapshot with config.json and model.safetensors." >&2
        echo "Obtain it yourself from https://huggingface.co/depth-anything/DA3-BASE; no automatic download." >&2
        exit 1
    fi
    CFG_ARGS+=(
        "$PROJECT_ROOT/cfg/geometry/geosvr_da3_ref_lerf.yaml"
        --depthanythingv3_repo_path "$DA3_REPO_PATH"
        --depthanythingv3_model_path "$DA3_MODEL_PATH"
    )
fi
if (( $# > 0 )); then
    SCENES=("$@")
else
    SCENES=(figurines ramen teatime waldo_kitchen)
fi

for scene in "${SCENES[@]}"; do
    echo "Training SVRaster scene: $scene"
    python "$PROJECT_ROOT/train.py" \
        "${CFG_ARGS[@]}" \
        --source_path "$PROJECT_ROOT/datasets/lerf_mask/$scene" \
        --model_path "$SVRASTER_OUTPUT_ROOT/$scene" \
        --mast3r_repo_path "$MAST3R_REPO_PATH"
done
