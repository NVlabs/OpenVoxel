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
DATA_ROOT="${DATA_ROOT:-$PROJECT_ROOT/datasets}"
ARCHIVE_PATH="${1:-}"
if [[ -z "$ARCHIVE_PATH" || ! -f "$ARCHIVE_PATH" ]]; then
    echo "Usage: $0 /absolute/path/to/Ref-lerf.zip" >&2
    echo "Obtain the archive yourself from https://huggingface.co/datasets/FudanCVL/Ref-Lerf" >&2
    echo "This helper only prepares local files; it does not download data." >&2
    exit 1
fi
for tool in unzip rsync; do
    if ! command -v "$tool" >/dev/null 2>&1; then
        echo "Error: required command '$tool' is not available." >&2
        exit 1
    fi
done
TARGET_ROOT="$DATA_ROOT/Ref-lerf"
SCENES=(figurines ramen teatime waldo_kitchen)
mkdir -p "$DATA_ROOT"
EXTRACT_ROOT="$(mktemp -d "$DATA_ROOT/.ref_lerf_extract.XXXXXX")"
trap 'rm -rf -- "$EXTRACT_ROOT"' EXIT
unzip -q "$ARCHIVE_PATH" -d "$EXTRACT_ROOT"

SOURCE_ROOT=""
for candidate in \
    "$EXTRACT_ROOT/Ref-lerf" \
    "$EXTRACT_ROOT/Ref-Lerf" \
    "$EXTRACT_ROOT"; do
    complete=1
    for scene in "${SCENES[@]}"; do
        if [[ ! -d "$candidate/$scene" ]]; then
            complete=0
            break
        fi
    done
    if [[ "$complete" == "1" ]]; then
        SOURCE_ROOT="$candidate"
        break
    fi
done

if [[ -z "$SOURCE_ROOT" ]]; then
    echo "Error: the local archive does not contain all four scenes." >&2
    exit 1
fi

mkdir -p "$TARGET_ROOT"
rsync -a "$SOURCE_ROOT/" "$TARGET_ROOT/"

for scene in "${SCENES[@]}"; do
    for required in images json; do
        if [[ ! -d "$TARGET_ROOT/$scene/$required" ]]; then
            echo "Error: missing $scene/$required after extraction." >&2
            exit 1
        fi
    done
done

echo "Ref-LERF data is ready at: $TARGET_ROOT"
echo "Prepare COLMAP reconstruction inputs separately at: $DATA_ROOT/lerf_mask"
