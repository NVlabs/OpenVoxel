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

site_packages="$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
python -m pip install --upgrade --no-deps --target "$site_packages/openvoxel_dam_dependencies" \
  transformers==4.46.3 tokenizers==0.20.3 huggingface-hub==0.36.2
