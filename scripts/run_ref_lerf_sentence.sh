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
cd "$SCRIPT_DIR"

VL_MODEL="${VL_MODEL:-Qwen/Qwen3-VL-8B-Instruct}"
export OPENVOXEL_OUTPUT_ROOT="${OPENVOXEL_OUTPUT_ROOT:-$PROJECT_ROOT/outputs/lerf}"
echo "OpenVoxel output root: $OPENVOXEL_OUTPUT_ROOT"
QUERY_IMAGE="${QUERY_IMAGE:-config}"
case "$QUERY_IMAGE" in
    config) QUERY_IMAGE_ARGS=() ;;
    on) QUERY_IMAGE_ARGS=(--query-image) ;;
    off) QUERY_IMAGE_ARGS=(--no-query-image) ;;
    *) echo "QUERY_IMAGE must be one of: config, on, off" >&2; exit 2 ;;
esac
# read -r -a SEEDS <<< "${SEEDS:-9453 1234 502130 130502 2026}"
read -r -a SEEDS <<< "${SEEDS:-2026}"
if (( $# > 0 )); then
    DATASETS=("$@")
else
    DATASETS=(figurines ramen teatime waldo_kitchen)
fi

for scene in "${DATASETS[@]}"; do
    echo "Processing scene: $scene"
    scene_root="$OPENVOXEL_OUTPUT_ROOT/$scene"
    prefetch_lock="$scene_root/.sam2_prefetch.lock"
    while [[ -e "$prefetch_lock" ]]; do
        echo "Waiting for background SAM2 prefetch: $scene"
        sleep 10
    done
    image_count="$(find -H "$PROJECT_ROOT/datasets/lerf_mask/$scene/images" -maxdepth 1 -type f | wc -l)"
    mask_count=0
    if [[ -d "$scene_root/sam2_frame_masks_ours" ]]; then
        mask_count="$(find -H "$scene_root/sam2_frame_masks_ours" -maxdepth 1 -type f -name '*.pt' | wc -l)"
    fi
    if [[ "${OPENVOXEL_REUSE_COMPLETE_SAM2:-1}" == "1" && "$image_count" -gt 0 && "$mask_count" -eq "$image_count" ]]; then
        echo "Reusing complete SAM2 cache: $mask_count/$image_count frames"
    else
        python gen_sam2_frame_masks.py "$scene"
    fi
    python run_grouping_lift.py "$scene"
    python run_mask_to_visual_prompt_lift.py "$scene"
    for seed in "${SEEDS[@]}"; do
        echo "Processing scene: $scene with seed: $seed"
        python run_dam_captioning_ref_ovs.py --dataset_name "$scene" --seed "$seed"
        python run_qwenvl_reason_caption_ref_ovs_modified.py "$scene" "$VL_MODEL" "$seed"
        python run_group_and_caption_to_scene_graph.py "$scene"
        python run_qwenvl_ref_seg.py "$scene" "$VL_MODEL" "$seed" "${QUERY_IMAGE_ARGS[@]}"
    done
done
