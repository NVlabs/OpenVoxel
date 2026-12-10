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

"""Export viewable RGB/group/overlay panels for the active voxel grouping."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import cv2
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import cfg, update_config
from src.dataloader.data_pack import DataPack
from src.sparse_voxel_model import SparseVoxelModel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("scene")
    parser.add_argument("--output-root", type=Path, default=PROJECT_ROOT / "outputs" / "lerf")
    parser.add_argument("--save-dir", type=Path)
    parser.add_argument("--num-views", type=int, default=8)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--label-ids", action="store_true", help="Annotate sufficiently large connected components with group IDs")
    parser.add_argument("--frame-names", nargs="*", help="Render these exact camera frame names instead of evenly spaced views")
    return parser.parse_args()


def image_from_camera(camera) -> np.ndarray:
    rgb = camera.image.detach().cpu().permute(1, 2, 0).float().numpy()
    return (np.clip(rgb, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def add_title(image: Image.Image, title: str) -> Image.Image:
    bar = 30
    canvas = Image.new("RGB", (image.width, image.height + bar), "white")
    canvas.paste(image, (0, bar))
    ImageDraw.Draw(canvas).text((8, 7), title, fill="black")
    return canvas


def main() -> None:
    args = parse_args()
    scene_output = (args.output_root / args.scene).resolve()
    save_dir = (args.save_dir or scene_output / "grouping_visualization").resolve()
    save_dir.mkdir(parents=True, exist_ok=True)

    update_config(str(scene_output / "config.yaml"))
    cfg.model.model_path = str(scene_output)
    source_path = Path(cfg.data.source_path)
    if not source_path.is_absolute():
        cfg.data.source_path = str(
            (PROJECT_ROOT / "scripts" / source_path).resolve())
    data_pack = DataPack(cfg.data, cfg.model.white_background)
    train_cameras = data_pack.get_train_cameras()

    voxel_model = SparseVoxelModel(cfg.model)
    voxel_model.load_iteration()
    pruned_model = scene_output / "pruned_model.pt"
    if pruned_model.is_file():
        voxel_model.load(str(pruned_model))
    pooling = voxel_model.pooling_to_rate(train_cameras, max_rate=0.0)
    invmap = pooling["invmap"].cpu()
    voxel_ids = torch.load(scene_output / "voxel_ids.pt", map_location="cpu", weights_only=True)
    if len(voxel_ids) != len(pooling["vox_center"]):
        raise ValueError(f"voxel_ids has {len(voxel_ids)} entries, expected {len(pooling['vox_center'])}")
    voxel_to_group = voxel_ids[invmap].long()

    if args.frame_names:
        camera_by_name = {camera.image_name: camera for camera in train_cameras}
        missing = sorted(set(args.frame_names) - set(camera_by_name))
        if missing:
            raise KeyError(f"Unknown camera frame names: {missing}")
        selected_cameras = [camera_by_name[name] for name in args.frame_names]
    else:
        select = np.linspace(
            0,
            len(train_cameras) - 1,
            min(args.num_views, len(train_cameras)),
            dtype=int,
        )
        selected_cameras = [train_cameras[index] for index in select]

    max_group = int(voxel_to_group.max().item()) if voxel_to_group.numel() else 0
    # A deterministic high-saturation palette makes neighboring IDs easier to
    # distinguish than independent RGB samples (which can look accidentally
    # identical, especially under the translucent overlay).
    hsv = np.zeros((max_group + 1, 1, 3), dtype=np.uint8)
    ids = np.arange(max_group + 1, dtype=np.int64)
    hsv[:, 0, 0] = ((ids * 47 + args.seed) % 180).astype(np.uint8)
    hsv[:, 0, 1] = 210
    hsv[:, 0, 2] = 245
    colors = torch.from_numpy(cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)[:, 0])
    colors[0] = 0

    panels: list[Image.Image] = []
    with torch.no_grad():
        for camera in selected_cameras:
            frame_name = camera.image_name
            cache_path = scene_output / "grouping_frame_cache" / f"{frame_name}.pt"
            hit_voxel = None
            if cache_path.is_file():
                cached = torch.load(cache_path, map_location="cpu")
                hit_voxel = cached.get("hit_vox_id")
            if hit_voxel is None:
                hit_voxel = voxel_model.render(camera, output_depth=True, output_T=True, ss=1)["hit_vox_id"].cpu()
            hit_voxel = hit_voxel.long().cpu()
            target_shape = (camera.image_height, camera.image_width)
            if tuple(hit_voxel.shape) != target_shape:
                hit_voxel = F.interpolate(
                    hit_voxel[None, None].float(), size=target_shape, mode="nearest"
                )[0, 0].long()
            valid = (hit_voxel >= 0) & (hit_voxel < len(voxel_to_group))
            label_map = torch.zeros_like(hit_voxel)
            label_map[valid] = voxel_to_group[hit_voxel[valid]]

            rgb = image_from_camera(camera)
            group_rgb = colors[label_map.clamp(min=0, max=max_group)].numpy()
            occupied = label_map.numpy() > 0
            overlay = rgb.copy()
            overlay[occupied] = (
                0.42 * rgb[occupied].astype(np.float32)
                + 0.58 * group_rgb[occupied].astype(np.float32)
            ).astype(np.uint8)

            if args.label_ids:
                annotated = Image.fromarray(group_rgb)
                draw = ImageDraw.Draw(annotated)
                label_np = label_map.numpy()
                for group_id in np.unique(label_np):
                    if group_id <= 0:
                        continue
                    count, _, stats, centroids = cv2.connectedComponentsWithStats(
                        (label_np == group_id).astype(np.uint8), connectivity=8
                    )
                    for component in range(1, count):
                        if stats[component, cv2.CC_STAT_AREA] < 180:
                            continue
                        x, y = centroids[component]
                        text = str(int(group_id))
                        draw.text((x + 1, y + 1), text, fill="black", stroke_width=2, stroke_fill="black")
                        draw.text((x, y), text, fill="white", stroke_width=1, stroke_fill="black")
                group_rgb = np.asarray(annotated)
            triptych = np.concatenate([rgb, group_rgb, overlay], axis=1)
            panel = add_title(
                Image.fromarray(triptych),
                f"{frame_name}   |   RGB                         GROUPING                         OVERLAY",
            )
            panel.save(save_dir / f"{frame_name}.png")
            panels.append(panel)

    thumb_width = 1500
    resized = [panel.resize((thumb_width, round(panel.height * thumb_width / panel.width))) for panel in panels]
    sheet = Image.new("RGB", (thumb_width, sum(panel.height for panel in resized)), "white")
    y = 0
    for panel in resized:
        sheet.paste(panel, (0, y))
        y += panel.height
    sheet.save(save_dir / "contact_sheet.png")
    print(f"Saved {len(panels)} view panels and contact sheet to {save_dir}")


if __name__ == "__main__":
    main()
