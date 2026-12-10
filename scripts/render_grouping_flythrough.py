#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

"""Render a periodic RGB/grouping/overlay fly-through for active voxel groups."""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import sys

import cv2
import imageio.v2 as imageio
import numpy as np
import torch
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.cameras import MiniCam
from src.config import cfg, update_config
from src.dataloader.data_pack import DataPack
from src.sparse_voxel_model import SparseVoxelModel
from src.utils.camera_utils import interpolate_poses


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("scene")
    parser.add_argument("--output-root", type=Path, default=PROJECT_ROOT / "outputs" / "lerf")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--frames", type=int, default=299)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def to_u8(rendering: torch.Tensor) -> np.ndarray:
    image = rendering.detach().float().clamp(0, 1).cpu().permute(1, 2, 0).numpy()
    return (image * 255.0 + 0.5).astype(np.uint8)


def add_header(rgb: np.ndarray, grouping: np.ndarray, overlay: np.ndarray) -> np.ndarray:
    frame = np.concatenate([rgb, grouping, overlay], axis=1)
    header = np.full((32, frame.shape[1], 3), 255, dtype=np.uint8)
    width = rgb.shape[1]
    for index, title in enumerate(("RGB", "GROUPING", "OVERLAY")):
        cv2.putText(
            header, title, (index * width + 10, 23), cv2.FONT_HERSHEY_SIMPLEX,
            0.62, (25, 25, 25), 1, cv2.LINE_AA,
        )
    return np.concatenate([header, frame], axis=0)


def main() -> None:
    args = parse_args()
    scene_output = (args.output_root / args.scene).resolve()
    output = (args.output or scene_output / "grouping_visualization" / f"{args.scene}_grouping_flythrough.mp4").resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    frame_dir = output.parent / f"{output.stem}_frames"
    if frame_dir.exists() and not args.resume:
        shutil.rmtree(frame_dir)
    frame_dir.mkdir(parents=True, exist_ok=True)

    update_config(str(scene_output / "config.yaml"))
    data_pack = DataPack(cfg.data, cfg.model.white_background)
    train_cameras = data_pack.get_train_cameras()

    voxel_model = SparseVoxelModel(cfg.model)
    voxel_model.load_iteration()
    pruned_model = scene_output / "pruned_model.pt"
    if pruned_model.is_file():
        voxel_model.load(str(pruned_model))

    pooling = voxel_model.pooling_to_rate(train_cameras, max_rate=0.0)
    invmap = pooling["invmap"].long()
    voxel_ids = torch.load(scene_output / "voxel_ids.pt", map_location="cpu", weights_only=True).long()
    if len(voxel_ids) != len(pooling["vox_center"]):
        raise ValueError(f"voxel_ids has {len(voxel_ids)} entries, expected {len(pooling['vox_center'])}")

    generator = torch.Generator().manual_seed(args.seed)
    max_group = int(voxel_ids.max().item()) if voxel_ids.numel() else 0
    group_colors = torch.randint(45, 256, (max_group + 1, 3), generator=generator).float() / 255.0
    group_colors[0] = 0
    original_voxel_groups = voxel_ids.to(invmap.device)[invmap]
    voxel_colors = group_colors.to(invmap.device)[original_voxel_groups].contiguous()

    camera_positions = torch.stack([camera.position for camera in train_cameras])
    key_frame_ids = [0]
    for _ in range(3):
        farthest = torch.cdist(camera_positions[key_frame_ids], camera_positions).amin(0).argmax().item()
        key_frame_ids.append(farthest)
    key_frame_ids[1], key_frame_ids[2] = key_frame_ids[2], key_frame_ids[1]
    key_poses = [train_cameras[index].c2w.cpu().numpy() for index in key_frame_ids]
    poses = interpolate_poses(key_poses, n_frame=args.frames, periodic=True)

    reference = train_cameras[0]
    cameras = [
        MiniCam(
            c2w=pose,
            fovx=reference.fovx,
            fovy=reference.fovy,
            width=reference.image_width,
            height=reference.image_height,
            near=reference.near,
        )
        for pose in poses
    ]
    print(f"Key camera indices: {key_frame_ids}")

    with torch.no_grad():
        for index, camera in enumerate(tqdm(cameras, desc="Rendering fly-through")):
            frame_path = frame_dir / f"{index:05d}.png"
            if args.resume and frame_path.is_file():
                continue
            rgb_package = voxel_model.render(camera, output_T=True)
            group_package = voxel_model.render(
                camera, color_mode=voxel_colors, output_T=True, output_depth=True
            )
            rgb = to_u8(rgb_package["color"])
            grouping = to_u8(group_package["color"])
            occupied = ((1.0 - group_package["T"][0]).detach().cpu().numpy() > 0.01)
            grouping[~occupied] = 0
            overlay = rgb.copy()
            overlay[occupied] = (
                0.42 * rgb[occupied].astype(np.float32)
                + 0.58 * grouping[occupied].astype(np.float32)
            ).astype(np.uint8)
            imageio.imwrite(frame_path, add_header(rgb, grouping, overlay))

    frame_paths = [frame_dir / f"{index:05d}.png" for index in range(args.frames)]
    missing = [path for path in frame_paths if not path.is_file()]
    if missing:
        raise RuntimeError(f"Missing {len(missing)} rendered frames; rerun with --resume")
    with imageio.get_writer(
        output, fps=args.fps, codec="libx264", quality=8, macro_block_size=2
    ) as writer:
        for frame_path in tqdm(frame_paths, desc="Encoding video"):
            writer.append_data(imageio.imread(frame_path))
    print(f"Saved fly-through video to {output}")
    print(f"Rendered frames retained at {frame_dir}")


if __name__ == "__main__":
    main()
