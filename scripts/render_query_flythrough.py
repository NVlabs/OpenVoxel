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

"""Render official retrieval matches while moving between registered scene cameras.

Plan JSON is a list of scenes with scene, view (frame stem), keyframes (two or
more registered frame stems), and queries (zero-based indices within the view,
or {"view": "frame_00162", "ordinal": 2} for an expression from another view).
The output root contains each scene's pruned model, voxel groups and matches.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import cv2
import imageio.v2 as imageio
from matplotlib import get_data_path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation, RotationSpline, Slerp
import torch
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def camera_path(cameras, frames):
    poses = np.stack([cam.c2w.cpu().numpy() for cam in cameras])
    rotations = Rotation.from_matrix(poses[:, :3, :3])
    shifts = np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=1)
    turns = (rotations[:-1].inv() * rotations[1:]).magnitude()
    # Parameterize by both translation and rotation so nearby anchors do not stall the camera.
    increments = shifts / max(float(shifts.sum()), 1e-8) + turns / max(float(turns.sum()), 1e-8)
    if (increments < 1e-8).any():
        raise ValueError("Adjacent camera anchors must differ")
    t = np.r_[0.0, np.cumsum(increments)]
    progress = np.linspace(0, 1, frames)
    # Ease only at scene boundaries. Motion continues through query changes.
    time = (t[-1] * (progress - 0.45 * np.sin(2*np.pi*progress) / (2*np.pi)))
    positions = PchipInterpolator(t, poses[:, :3, 3], axis=0)(time)
    rotation_curve = Slerp(t, rotations) if len(poses) == 2 else RotationSpline(t, rotations)
    matrices = np.tile(np.eye(4, dtype=np.float32), (frames, 1, 1))
    matrices[:, :3, :3] = rotation_curve(time).as_matrix()
    matrices[:, :3, 3] = positions
    return matrices


def target_mask(hits, palette, allowed):
    return ((hits >= 0) & torch.isin(palette[hits.clamp_min(0)], allowed)).cpu().numpy()


def resolve_queries(shot, scene_dir, reference, seed):
    matches_path = scene_dir / f"ref_lerf_matches_{seed}.json"
    matches = json.loads(matches_path.read_text())
    query_paths = {}
    result = []
    for query in shot["queries"]:
        view_name, ordinal = (query["view"], query["ordinal"]) if isinstance(query, dict) else (shot["view"], query)
        query_path = reference / shot["scene"] / "json/test_json" / (view_name + ".json")
        query_paths[view_name] = query_path
        view = json.loads(query_path.read_text())
        if Path(view["info"]["name"]).stem != view_name:
            raise ValueError(f"Query frame mismatch in {query_path}")
        if type(ordinal) is not int or not 0 <= ordinal < len(view["object"]):
            raise ValueError(f"Query index {ordinal} outside {query_path}")
        entry = view["object"][ordinal]
        raw = entry["sentence"]
        raw = raw[0] if isinstance(raw, list) else raw
        # This is the opaque join key used when the official retrieval saved its matches.
        key = entry["segmentation"]
        selected = matches[view_name][key]
        if isinstance(selected, int):
            selected = [selected]
        if not isinstance(selected, list) or any(type(i) is not int or i <= 0 for i in selected):
            raise ValueError(f"Unexpected selected IDs for {key}: {selected}")
        result.append(dict(view=view_name, ordinal=ordinal, query=raw, key=key, ids=selected))
    return result, matches_path, list(query_paths.values())


def panel(scene, query, size):
    width, height = size
    page = Image.new("RGB", size, (23, 27, 29))
    draw = ImageDraw.Draw(page)
    inset = round(width * 0.10)
    fonts = Path(get_data_path()) / "fonts/ttf"
    title = ImageFont.truetype(str(fonts / "DejaVuSans-Bold.ttf"), 22)
    meta = ImageFont.truetype(str(fonts / "DejaVuSans.ttf"), 22)
    draw.text((inset, 63), "OpenVoxel", fill=(247, 244, 237), font=title, anchor="la")
    draw.line((inset, 110, width-inset, 110), fill=(74, 78, 77), width=1)
    draw.rounded_rectangle((inset, height-72, inset+16, height-56), radius=4,
                           fill=(49, 119, 113), outline=(95, 242, 216), width=2)
    draw.text((inset+27, height-73), "Predicted group", font=meta, fill=(179, 186, 181), anchor="lt")
    draw.text((inset, 143), scene.replace("_", " ").title(), font=meta, fill=(233, 190, 107))
    for font_size in range(32, 19, -1):
        font = ImageFont.truetype(str(fonts / "DejaVuSans.ttf"), font_size)
        lines = []
        for word in query.split():
            if lines and draw.textlength(lines[-1] + " " + word, font=font) <= width - 2 * inset:
                lines[-1] += " " + word
            else:
                lines.append(word)
        spacing = round(font_size * 1.35)
        if len(lines) * spacing < 0.52 * height:
            break
    top = int(height * 0.40)
    if query:
        draw.text((inset, top - 36), "Query", font=meta, fill=(167, 175, 174), anchor="lt")
    for i, line in enumerate(lines):
        draw.text((inset, top + i*spacing), line, font=font, fill=(247, 244, 237), anchor="lt")
    return np.asarray(page)


def highlight(rgb, mask, strength):
    mask = mask.astype(np.uint8)
    edge = cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    alpha = cv2.GaussianBlur(0.28 * mask.astype(np.float32) + 0.65 * edge, (3, 3), 0.6)
    alpha = (strength * np.clip(alpha, 0, 0.95))[..., None]
    return np.round(rgb * (1 - alpha) + np.array([95, 242, 216]) * alpha).astype(np.uint8)


def render_scene(shot, args, writer, first_frame):
    from src.cameras import MiniCam
    from src.config import cfg, update_config
    from src.dataloader.data_pack import DataPack
    from src.sparse_voxel_model import SparseVoxelModel

    scene = shot["scene"]
    scene_dir = (args.output_root / scene).resolve(strict=True)
    queries, matches_path, query_paths = resolve_queries(shot, scene_dir, args.dataset_root, args.seed)
    if not queries or len(shot["keyframes"]) < 2:
        raise ValueError(f"Supply queries and at least two registered cameras for {scene}")
    per_query = round(args.seconds * args.fps)
    n = len(queries) * per_query
    update_config(str(scene_dir / "config.yaml"))
    if args.reconstruction_root:
        cfg.data.source_path = str((args.reconstruction_root / scene).resolve(strict=True))
    cameras = DataPack(cfg.data, cfg.model.white_background).get_train_cameras()
    by_name = {cam.image_name: cam for cam in cameras}
    reference = by_name[shot["view"]]
    matrices = camera_path([by_name[k] for k in shot["keyframes"]], n)

    model = SparseVoxelModel(cfg.model)
    model.load(str(scene_dir / "pruned_model.pt"))
    groups = torch.load(scene_dir / "voxel_ids.pt", weights_only=True, map_location="cuda").reshape(-1)
    pooling = model.pooling_to_rate(cameras, max_rate=0.0)
    if groups.numel() != len(pooling["vox_center"]):
        raise ValueError(f"Voxel group count does not match the pruned geometry for {scene}")
    palette = groups[pooling["invmap"].long()]
    del pooling
    allowed = [torch.tensor(q["ids"], dtype=palette.dtype, device=palette.device) for q in queries]
    reference_hits = {}
    for q, ids in zip(queries, allowed):
        view = q["view"]
        if view not in reference_hits:
            reference_hits[view] = model.render(by_name[view], output_depth=True, output_T=True, ss=1)["hit_vox_id"].long()
        # Check the same-view result against the saved inference output before flying away.
        basename = q["key"].split(".")[0].split("_")[-1].replace("/", "") + ".png"
        prediction = scene_dir / f"ref_lerf_ours_masks_{args.seed}" / basename
        official = np.asarray(Image.open(prediction).convert("L")) > 0
        rendered = target_mask(reference_hits[view], palette, ids).squeeze()
        cropped = rendered[:official.shape[0], :official.shape[1]]
        if not np.array_equal(cropped, official):
            raise ValueError(f"Projected group IDs differ from the official prediction for {prediction}")
        q["official_prediction_sha256"] = sha256(prediction)

    width, height = 1440, 810
    video_w = round(height * reference.image_width / reference.image_height)
    sidebar = (width - video_w, height)
    if sidebar[0] < 260:
        raise ValueError("This layout needs a 4:3-like capture with room for the query")
    panels = [panel(scene, q["query"], sidebar) for q in queries]
    panel_base = panel(scene, "", sidebar)
    visible = [[] for q in queries]
    ramp = max(2, round(args.fps * 0.24))
    for i, pose in enumerate(tqdm(matrices, desc=scene)):
        j, beat = divmod(i, per_query)
        cam = MiniCam(pose, reference.fovx, reference.fovy, reference.image_width, reference.image_height,
                      reference.near, reference.cx_p, reference.cy_p)
        package = model.render(cam, output_depth=True, output_T=True, ss=1)
        rgb = (package["color"].detach().clamp(0, 1).permute(1, 2, 0) * 255).round().byte().cpu().numpy()
        hit = package["hit_vox_id"].long().reshape(rgb.shape[:2])
        mask = target_mask(hit, palette, allowed[j])
        visible[j].append(float(mask.mean()))
        fade = min(1.0, (beat + 1)/ramp, (per_query - beat)/ramp)
        amount = fade * fade * (3 - 2 * fade)
        image = cv2.resize(highlight(rgb, mask, amount), (video_w, height), interpolation=cv2.INTER_LINEAR)
        side = cv2.addWeighted(panels[j], amount, panel_base, 1 - amount, 0)
        frame = np.concatenate((image, side), axis=1)
        boundary = min(1.0, (i + 1)/ramp, (n - i)/ramp)
        if boundary < 1.0:
            frame = cv2.convertScaleAbs(frame, alpha=boundary)
        writer.append_data(frame)
    for j, q in enumerate(queries):
        q["start_frame"] = first_frame + j * per_query
        q["end_frame_exclusive"] = q["start_frame"] + per_query
        q["visible_fraction_min_median_max"] = np.percentile(visible[j], [0, 50, 100]).tolist()
    assets = [scene_dir / f for f in ("config.yaml", "pruned_model.pt", "voxel_ids.pt", "scene_map.json")]
    provenance = {str(p): sha256(p) for p in [*assets, matches_path, *query_paths]}
    forwards = matrices[:, :3, 2]
    angle = np.rad2deg(np.arccos(np.clip(forwards[0] @ forwards[-1], -1, 1)))
    centers = matrices[:, :3, 3]
    movement = dict(start_end_optical_axis_degrees=float(angle),
                    start_end_distance_scene_units=float(np.linalg.norm(centers[-1] - centers[0])),
                    path_length_scene_units=float(np.linalg.norm(np.diff(centers, axis=0), axis=1).sum()))
    return dict(scene=scene, view=shot["view"], keyframes=shot["keyframes"], queries=queries,
                movement=movement, sha256=provenance), n


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("plan", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--output-root", type=Path, default=PROJECT_ROOT / "outputs/lerf")
    cli.add_argument("--dataset-root", type=Path, default=PROJECT_ROOT / "datasets/Ref-lerf")
    cli.add_argument("--reconstruction-root", type=Path, help="Override source_path with ROOT/SCENE for relocated captures")
    cli.add_argument("--seed", type=int, default=0)
    cli.add_argument("--fps", type=int, default=24)
    cli.add_argument("--seconds", type=float, default=4.5, help="Seconds per query")
    args = cli.parse_args()
    if args.fps < 1 or args.seconds < 1:
        cli.error("--fps and --seconds must be at least one")
    plan = json.loads(args.plan.read_text())
    if not plan:
        cli.error("The shot list is empty")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    working = args.output.with_name(args.output.stem + ".partial.mp4")
    manifest = dict(seed=args.seed, fps=args.fps, plan_sha256=sha256(args.plan), scenes=[])
    frames = 0
    with torch.no_grad(), imageio.get_writer(working, fps=args.fps, codec="libx264", quality=None, pixelformat="yuv420p",
                                             macro_block_size=2, ffmpeg_params=["-crf", "18", "-movflags", "+faststart"]) as writer:
        for shot in plan:
            metadata, count = render_scene(shot, args, writer, frames)
            frames += count
            manifest["scenes"].append(metadata)
    working.replace(args.output)
    manifest.update(frames=frames, sha256=sha256(args.output))
    args.output.with_suffix(".json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
