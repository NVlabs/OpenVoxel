# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

"""Shared output-root selection for OpenVoxel command-line scripts."""

from __future__ import annotations

import os


def scene_output_root(project_root: str, data_source: str, dataset_name: str):
    """Return one scene directory, optionally under OPENVOXEL_OUTPUT_ROOT.

    OPENVOXEL_OUTPUT_ROOT names the base containing scene directories. When it
    is absent, retain the released outputs/<data_source>/<scene> behavior.
    """
    configured = os.environ.get("OPENVOXEL_OUTPUT_ROOT")
    if configured:
        base = (
            configured if os.path.isabs(configured)
            else os.path.join(project_root, configured)
        )
    else:
        base = os.path.join(project_root, "outputs", data_source)
    return os.path.abspath(os.path.join(base, dataset_name))
