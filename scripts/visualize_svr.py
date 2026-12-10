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

"""Export RGB/SVR/error panels for a trained sparse-voxel reconstruction."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import cfg, update_config
from src.dataloader.data_pack import DataPack
from src.sparse_voxel_model import SparseVoxelModel
from src.utils.image_utils import im_tensor2np, viz_tensordepth


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("scene")
    parser.add_argument(
        "--output-root", type=Path,
        default=PROJECT_ROOT / "outputs" / "lerf")
    parser.add_argument("--save-dir", type=Path)
    parser.add_argument("--num-views", type=int, default=8)
    parser.add_argument("--frame-names", nargs="*")
    return parser.parse_args()


def titled_panel(reference: np.ndarray, rendering: np.ndarray, frame: str):
    error = np.abs(reference - rendering)
    mse = float(np.mean((reference - rendering) ** 2))
    psnr = float(-10.0 * np.log10(max(mse, 1e-12)))
    ref_u8 = (np.clip(reference, 0, 1) * 255 + 0.5).astype(np.uint8)
    render_u8 = (np.clip(rendering, 0, 1) * 255 + 0.5).astype(np.uint8)
    error_u8 = (np.clip(error * 4, 0, 1) * 255 + 0.5).astype(np.uint8)
    row = np.concatenate([ref_u8, render_u8, error_u8], axis=1)
    header = Image.new("RGB", (row.shape[1], 30), "white")
    draw = ImageDraw.Draw(header)
    width = ref_u8.shape[1]
    draw.text((8, 7), f"RGB: {frame}", fill="black")
    draw.text((width + 8, 7), f"SVR (PSNR {psnr:.2f} dB)", fill="black")
    draw.text((2 * width + 8, 7), "4x ABSOLUTE ERROR", fill="black")
    panel = Image.new("RGB", (row.shape[1], row.shape[0] + 30), "white")
    panel.paste(header, (0, 0))
    panel.paste(Image.fromarray(row), (0, 30))
    return panel, {
        "frame": frame,
        "mse": mse,
        "psnr": psnr,
        "mean_abs_error": float(error.mean()),
    }


def main() -> None:
    args = parse_args()
    scene_output = (args.output_root / args.scene).resolve()
    save_dir = (
        args.save_dir or scene_output / "svr_visualization").resolve()
    save_dir.mkdir(parents=True, exist_ok=True)

    update_config(str(scene_output / "config.yaml"))
    # The selected output root is authoritative; legacy config files may
    # contain model paths relative to an old scripts/ working directory.
    cfg.model.model_path = str(scene_output)
    source_path = Path(cfg.data.source_path)
    if not source_path.is_absolute():
        cfg.data.source_path = str(
            (PROJECT_ROOT / "scripts" / source_path).resolve())
    cameras = DataPack(
        cfg.data, cfg.model.white_background).get_train_cameras()
    if args.frame_names:
        camera_by_name = {camera.image_name: camera for camera in cameras}
        missing = sorted(set(args.frame_names) - set(camera_by_name))
        if missing:
            raise KeyError(f"Unknown camera frame names: {missing}")
        selected = [camera_by_name[name] for name in args.frame_names]
    else:
        indices = np.linspace(
            0, len(cameras) - 1, min(args.num_views, len(cameras)),
            dtype=int)
        selected = [cameras[index] for index in indices]

    model = SparseVoxelModel(cfg.model)
    model.load_iteration()
    rows = []
    panels = []
    geometry_panels = []
    with torch.no_grad():
        for camera in selected:
            result = model.render(
                camera, output_depth=True, output_normal=True,
                output_T=True, ss=1)
            reference = camera.image.float().permute(1, 2, 0).numpy()
            rendering = (
                result["color"].float().cpu().permute(1, 2, 0).numpy())
            panel, row = titled_panel(
                reference, rendering, camera.image_name)
            panel.save(save_dir / f"{camera.image_name}.png")
            panels.append(panel)
            rows.append(row)

            alpha = 1 - result["T"][0]
            depth = viz_tensordepth(result["depth"][0], alpha)
            normal = im_tensor2np(result["normal"] * 0.5 + 0.5)
            alpha_rgb = im_tensor2np(alpha)[..., None].repeat(3, axis=-1)
            geometry = np.concatenate([depth, normal, alpha_rgb], axis=1)
            geometry_header = Image.new(
                "RGB", (geometry.shape[1], 30), "white")
            geometry_draw = ImageDraw.Draw(geometry_header)
            width = depth.shape[1]
            geometry_draw.text(
                (8, 7), f"EXPECTED DEPTH: {camera.image_name}",
                fill="black")
            geometry_draw.text(
                (width + 8, 7), "RENDERED NORMAL", fill="black")
            geometry_draw.text(
                (2 * width + 8, 7), "ALPHA", fill="black")
            geometry_panel = Image.new(
                "RGB", (geometry.shape[1], geometry.shape[0] + 30), "white")
            geometry_panel.paste(geometry_header, (0, 0))
            geometry_panel.paste(Image.fromarray(geometry), (0, 30))
            geometry_panel.save(
                save_dir / f"{camera.image_name}_geometry.png")
            geometry_panels.append(geometry_panel)

    sheet_width = 1500
    thumbnails = [
        panel.resize((
            sheet_width, round(panel.height * sheet_width / panel.width)))
        for panel in panels
    ]
    sheet = Image.new(
        "RGB", (sheet_width, sum(image.height for image in thumbnails)),
        "white")
    y = 0
    for image in thumbnails:
        sheet.paste(image, (0, y))
        y += image.height
    sheet.save(save_dir / "contact_sheet.png")
    geometry_thumbnails = [
        panel.resize((
            sheet_width, round(panel.height * sheet_width / panel.width)))
        for panel in geometry_panels
    ]
    geometry_sheet = Image.new(
        "RGB", (
            sheet_width,
            sum(image.height for image in geometry_thumbnails)),
        "white")
    y = 0
    for image in geometry_thumbnails:
        geometry_sheet.paste(image, (0, y))
        y += image.height
    geometry_sheet.save(save_dir / "geometry_contact_sheet.png")
    report = {
        "scene": args.scene,
        "model_path": str(scene_output),
        "mean_psnr": float(np.mean([row["psnr"] for row in rows])),
        "frames": rows,
    }
    (save_dir / "report.json").write_text(
        json.dumps(report, indent=2) + "\n")
    print(
        f"Saved {len(panels)} SVR and geometry panels to {save_dir}")


if __name__ == "__main__":
    main()
