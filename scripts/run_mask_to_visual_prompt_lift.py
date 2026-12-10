# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

import os
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
print("PROJECT_ROOT:", PROJECT_ROOT)

import argparse
import hashlib
import json
import shutil
import sys
import yaml

from typing import Any, Dict, List, Optional, Tuple

import cv2
import time
import numpy as np
from tqdm import tqdm, trange
import imageio
from scipy.interpolate import make_interp_spline
import matplotlib.pyplot as plt
from IPython.display import Image, Video

import torch
# from osprey_inference import Osprey
sys.path.insert(0, PROJECT_ROOT)

from src.config import cfg, update_argparser, update_config

from src.dataloader.data_pack import DataPack
from src.sparse_voxel_model import SparseVoxelModel
from src.cameras import MiniCam
from src.utils.image_utils import im_tensor2np, viz_tensordepth
from src.utils.activation_utils import shzero2rgb, rgb2shzero
from src.utils.octree_utils import level_2_vox_size, octpath_decoding, build_grid_pts_link
from src.utils.fuser_utils_lift import Fuser, GroupFuser
from src.utils.camera_utils import interpolate_poses

import svraster_cuda
import os
import gc
import imageio

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# # Load Osprey model
# osprey_ = Osprey(model_path='../../Osprey/demo/checkpoints/Osprey-7b')

parser = argparse.ArgumentParser(
    description="Render benchmark-agnostic visual prompts for predicted groups."
)
parser.add_argument("dataset_name")
parser.add_argument("data_source", nargs="?", default="lerf")
parser.add_argument(
    "--min-visible-frames",
    type=int,
    default=None,
    help="Override the shared minimum number of rendered frames per group.",
)
args = parser.parse_args()

dataset_name = args.dataset_name
data_source = args.data_source
with open(os.path.join(PROJECT_ROOT, "cfg", "lerf", "downstream.yaml"), "r") as f:
    downstream_config = yaml.safe_load(f) or {}
visual_prompt_config = downstream_config.get("visual_prompt", {})
min_visible_frames = (
    int(visual_prompt_config.get("min_visible_frames", 10))
    if args.min_visible_frames is None
    else args.min_visible_frames
)
write_full_streams = bool(visual_prompt_config.get("write_full_streams", False))
if min_visible_frames < 1:
    parser.error("--min-visible-frames must be at least 1")
print(
    "VISUAL_PROMPT_POLICY:",
    f"min_visible_frames={min_visible_frames}",
    f"write_full_streams={write_full_streams}",
    "(config)" if args.min_visible_frames is None else "(CLI override)",
)

from output_paths import scene_output_root
OUTPUT_ROOT = scene_output_root(PROJECT_ROOT, data_source, dataset_name)
print("OUTPUT_ROOT:", OUTPUT_ROOT)

model_path = OUTPUT_ROOT
update_config(os.path.join(model_path, 'config.yaml'))

# Load data
print(cfg.data)
print(os.path.isdir(cfg.data['source_path']))
data_pack = DataPack(cfg.data, cfg.model.white_background)
tr_cams = data_pack.get_train_cameras()

# Load model
# Load model
voxel_model = SparseVoxelModel(cfg.model)
loaded_iter = voxel_model.load_iteration()
pruned_model_path = os.path.join(OUTPUT_ROOT, "pruned_model.pt")
original_num_voxels = voxel_model.num_voxels
prune_mask_path = os.path.join(OUTPUT_ROOT, "prune_mask.pt")
if os.path.isfile(pruned_model_path):
    voxel_model.load(pruned_model_path)
    useless_mask = torch.zeros(original_num_voxels, dtype=torch.bool)
    useless_mask[: original_num_voxels - voxel_model.num_voxels] = True
    print(f"Loaded cached pruned model from {pruned_model_path}")
elif os.path.isfile(prune_mask_path):
    useless_mask = torch.load(prune_mask_path, map_location="cpu", weights_only=True).to("cuda").bool()
    if useless_mask.numel() != voxel_model.num_voxels:
        raise ValueError(f"Cached prune mask has {useless_mask.numel()} entries; expected {voxel_model.num_voxels}")
    print(f"Loaded cached prune mask from {prune_mask_path}")
else:
    useless_mask = torch.ones([voxel_model.num_voxels], dtype=torch.bool, device="cuda")
    for cam in tr_cams:
        with torch.no_grad():
            max_w = voxel_model.render(cam, color_mode='dontcare', track_max_w=True)['max_w']
        useless_mask[max_w.squeeze(1) > 0] = False
    torch.save(useless_mask.cpu(), prune_mask_path)
    print(f"Saved prune mask to {prune_mask_path}")

if not os.path.isfile(pruned_model_path):
    voxel_model.pruning(useless_mask)
    voxel_model.save(pruned_model_path)
    print(f"Saved pruned model to {pruned_model_path}")
print(f"Remove {useless_mask.sum().item()} useless voxels.")
ori_sh0 = voxel_model.sh0.data.clone()
ori_shs = voxel_model.shs.data.clone()
geo_grid_ori = voxel_model._geo_grid_pts.data.clone()
ori_active_sh_degree = voxel_model.active_sh_degree

key_frame_ids = [] # Set to empty list to enable farthest point sampling
periodic = True
n_frames = 299

fovx = tr_cams[0].fovx
fovy = tr_cams[0].fovy
width = round(tr_cams[0].image_width * 1.0)
height = round(tr_cams[0].image_height * 1.0)
near = tr_cams[0].near


# Use farthest point sampling
if len(key_frame_ids) == 0:
    cam_pos = torch.stack([cam.position for cam in tr_cams])
    key_frame_ids = [0]
    for _ in range(3):
        farthest_id = torch.cdist(cam_pos[key_frame_ids], cam_pos).amin(0).argmax().item()
        key_frame_ids.append(farthest_id)
    key_frame_ids[1], key_frame_ids[2] = key_frame_ids[2], key_frame_ids[1]
    key_poses = [tr_cams[i].c2w.cpu().numpy() for i in key_frame_ids]

key_poses = [tr_cams[i].c2w.cpu().numpy() for i in key_frame_ids]
interp_poses = interpolate_poses(key_poses, n_frame=n_frames, periodic=periodic)

interp_cams = [
    MiniCam(
        c2w=pose,
        fovx=fovx, fovy=fovy,
        width=width, height=height,
        near=near)
    for pose in interp_poses
]



os.makedirs("example_"+dataset_name, exist_ok=True)
# print(voxel_model.vox_size.max()/voxel_model.vox_size.min())
# input()
with torch.no_grad():
    
    # Compute voxel pooling
    pooling_pack = voxel_model.pooling_to_rate(tr_cams, max_rate=0.0)
    # pooling_pack = voxel_model.pooling_to_level(max_level=13)
    vox_center = pooling_pack['vox_center']
    invmap = pooling_pack['invmap']
    print(f"Voxel pooling: {voxel_model.num_voxels} => {len(vox_center)}")
    
    # Define volume integrator
    finest_vox_size = level_2_vox_size(voxel_model.scene_extent, voxel_model.octlevel.max()).item()
    feat_volume = GroupFuser(
            xyz=vox_center,
            bandwidth=1 * finest_vox_size,
            use_trunc=True,
            fuse_tsdf=False,
            feat_dim=3,   ## originally radio_dim
            crop_border=0.,
            normal_weight=False,
            depth_weight=False,
            border_weight=False,
            use_half=True,
            vox_sizes = voxel_model.vox_size.squeeze())
    # print(vox_center.shape)
    feat_volume.load_from_previous(os.path.join(OUTPUT_ROOT, "feats/feature_volume_base.pt"))
feature = feat_volume.feature.nan_to_num_()
groups = feat_volume.groups
weight = feat_volume.center_weight
labels = torch.zeros((len(vox_center), 3), dtype=torch.float16, device='cuda')


# Assign labels based on groups
# time_start = time.time()
# Extract centers of objects in groups.objects
object_centers = torch.cat([obj['center'].unsqueeze(0) for obj in groups.objects.values()],0).float()

# Calculate the new positions of voxels
new_voxel_positions = (feature / weight.clamp_min(1e-20)).float().cuda()


def _chunked_argmin_squared_cdist(points: torch.Tensor,
                                  centers: torch.Tensor,
                                  max_chunk_points: int = 4096) -> torch.Tensor:
    """
    Memory‑efficient argmin over squared pairwise distances between points and centers.
    Avoids allocating the full (N_points x N_centers) distance matrix (which can cause OOM).
    """
    device = points.device
    labels_out = torch.empty(points.size(0), dtype=torch.long, device=device)

    # Precompute norms for (a - b)^2 = ||a||^2 + ||b||^2 - 2 a·b
    centers_norm = (centers ** 2).sum(1)              # (C,)
    centers_T = centers.t()                           # (3, C)

    for start in range(0, points.size(0), max_chunk_points):
        end = min(start + max_chunk_points, points.size(0))
        chunk = points[start:end]                     # (B,3)
        chunk_norm = (chunk ** 2).sum(1, keepdim=True)  # (B,1)
        # squared distances: (B,C)
        d2 = chunk_norm + centers_norm.unsqueeze(0) - 2 * chunk @ centers_T
        labels_out[start:end] = d2.argmin(dim=1)

    return labels_out

# Find the nearest object center for each new position
labels = _chunked_argmin_squared_cdist(new_voxel_positions, object_centers)
# ids = object_ids[labels.long()]
ids = torch.tensor(list(groups.objects.keys()), device='cuda')[labels.long()]

# Assign id 0 to voxels whose smallest distance to object centers is larger than 10 * finest_voxel_size
# ids[distances.min(dim=1).values > 10 * finest_vox_size] = 0
mask_zero = (feature == 0).all(dim=1)
ids[mask_zero] = 0

ids_path = os.path.join(OUTPUT_ROOT, "voxel_ids.pt")
if os.path.isfile(ids_path):
    print(f"Loading voxel IDs from {ids_path}")
    ids = torch.load(ids_path, map_location=device)
else:
    print("no ids file found, generating new ids")


torch.manual_seed(9453)
colors = torch.rand((16384, 3)).half().cuda()
colors[0]*=0

labels = colors[ids.long()]

# just make sure the features are correctly loaded by running some inference for some views
# skip_view = 1 if len(tr_cams) < 50 else 2
skip_view = 1 if len(tr_cams) < 50 else len(tr_cams)//100
with torch.no_grad():
    for cam in tr_cams[::len(tr_cams)//5]:
        # # use vox projection
        # render_pkg = voxel_model.render(cam, output_depth=True, output_T=True)
        # depth = render_pkg['depth'][0] / (1 - render_pkg['T'][0]).clamp_min(1e-6)
        # render_clscolor = feat_volume.project(cam=cam, depth=depth,feats=labels).float().cpu().numpy()
        

        # voxel_model.sh0.data[:] = rgb2shzero(labels[invmap])
        
        # voxel_model.shs.data[:] = 0
        render_pkg = voxel_model.render(cam, output_depth=True, output_T=True,ss=1)
        seg_vox_id = render_pkg['hit_vox_id'].cpu()
        # print(seg_vox_id.shape)
        # print(render_pkg['depth'].shape)
        # input()
        seg_id_np = seg_vox_id.cpu()
        HW = seg_id_np.shape        # shape H×W, each entry is a voxel‐id
        # get the color palette as an H×W×3 uint8 array
        palette = (labels[invmap].cpu())   # shape N×3, float in [0,1] → uint8 in [0,255]
        seg_rgb = palette[seg_id_np.view(-1)].view(HW[0], HW[1],3)  # shape H×W×3, each entry is a color
                        # fancy‐index → H×W×3 uint8 RGB map
        # convert seg_rgb from H×W×3 to 3×H×W
        seg_rgb = seg_rgb.permute(2, 0, 1)
        
        # input()
        # render_clscolor = im_tensor2np(voxel_model.render(cam)['color'].cpu())
        render_clscolor = im_tensor2np(seg_rgb)

        
        fig, ax = plt.subplots(nrows=1, ncols=2, figsize=(10,4))
        ax[0].imshow(im_tensor2np(cam.image))
        ax[1].imshow(render_clscolor)
        ax[0].axis('off')
        ax[1].axis('off')
        save_dir = os.path.join(OUTPUT_ROOT, 'hough_voting_single_view_loaded')
        os.makedirs(save_dir, exist_ok=True)
        plt.savefig(os.path.join(save_dir, cam.image_name+".png"))
    

    max_class = 0
    min_mask = 64.0
    erode_kernel = 3
    erode_iter = 2
    overlap_merge = True
    overlap_threshold = 0.99
    post_process = False
    discover_new_area = 128.0
    new_object_grid = 32
    min_side = 256  # minimum crop size
    save_img = False
    cnt = 0
    # for cam in tqdm((tr_cams[75:]+ tr_cams[:75])[::3]):
    torch.cuda.empty_cache()
    gc.collect()
    palette = (ids[invmap].cpu())
    video_dict = {} 
    # for cam in tqdm(tr_cams[::3]):
    
    # prepare video dicts for full‐res and cropped streams
    video_dict_full = {}
    video_dict_cropped = {}
    min_side = 256  # minimum crop size

    for cnt, cam in enumerate(tqdm(tr_cams[::skip_view])):
        # render and get seg ids and image
        render_pkg = voxel_model.render(cam, output_depth=True, output_T=True, ss=1)
        seg_vox_id = render_pkg['hit_vox_id'].cpu().numpy()           # H×W
        img_t = cam.image.cpu()                                        # 3×H×W
        img_np = im_tensor2np(img_t).astype(np.uint8)                  # H×W×3 RGB

        # prepare full‐res mask and objects
        # unique_ids = np.unique(seg_vox_id)
        seg_vox_id = render_pkg['hit_vox_id'].cpu()
        HW = seg_vox_id.shape       
         
        seg_map = palette[seg_vox_id.view(-1)].view(HW[0], HW[1])
        # set voxels with id -1 to black
        mask = (seg_vox_id == -1)
        seg_map[mask] *= 0
        # save one to see if it’s right
        # save_dir = os.path.join(OUTPUT_ROOT, 'hough_voting_sample')
        # os.makedirs(save_dir, exist_ok=True)
        # seg_np = (seg_map.numpy() * 255).astype(np.uint8)
        # imageio.imwrite(os.path.join(save_dir, f"{cam.image_name}_seg.png"), seg_np)
        # input()
        # extract unique labels in this segmentation map
        unique_labels = torch.unique(seg_map)
        seg_map_np = seg_map.cpu().numpy()  # convert to numpy for processing
        for obj_id in unique_labels:
            obj_id = int(obj_id)
            # print(obj_id)
            if obj_id == -1 or obj_id == 0:
                continue
            
            # single‐object full mask
            full_mask = (seg_map_np == int(obj_id)).astype(np.uint8) * 255   # H×W
            # Skip masks whose largest connected component area is below threshold
            binary = (full_mask > 0).astype(np.uint8)
            # print(binary.sum())
            if binary.sum() < min_mask*4:
                continue
            # draw full‐res boundary
            full_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
            contours, _ = cv2.findContours(full_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(full_bgr, contours, -1, (0,0,255), 2)
            full_boundary = cv2.cvtColor(full_bgr, cv2.COLOR_BGR2RGB)

            # full‐res masked image
            full_masked = img_np.copy()
            full_masked[full_mask == 0] = 0

            # init dict if needed
            if obj_id not in video_dict_full.keys():
                video_dict_full[obj_id] = {
                    "image": [img_np],
                    "mask": [full_mask],
                    "frame_id": [str(cam.image_name)],
                }

            # append full‐res frames
            else:
                # print("added")
                video_dict_full[obj_id]["image"].append(img_np)
                video_dict_full[obj_id]["mask"].append(full_mask)
                video_dict_full[obj_id]["frame_id"].append(str(cam.image_name))


            # --- now do cropping around this object ---
            # ys, xs = np.where(full_mask > 0)
            # if len(xs) and len(ys):
            #     x_min, x_max = xs.min(), xs.max()
            #     y_min, y_max = ys.min(), ys.max()
            #     w_box = x_max - x_min + 1
            #     h_box = y_max - y_min + 1
            #     side = max(w_box, h_box, min_side)
            #     cx = (x_min + x_max) // 2
            #     cy = (y_min + y_max) // 2
            #     x1 = max(cx - side//2, 0)
            #     y1 = max(cy - side//2, 0)
            #     x2 = min(x1 + side, img_np.shape[1])
            #     y2 = min(y1 + side, img_np.shape[0])
            # else:
            #     # fallback center crop
            #     h, w = img_np.shape[:2]
            #     side = min_side
            #     cx, cy = w//2, h//2
            #     x1 = max(cx - side//2, 0)
            #     y1 = max(cy - side//2, 0)
            #     x2 = min(x1 + side, w)
            #     y2 = min(y1 + side, h)

            # # crop & resize to 512×512
            # crop_img = img_np[y1:y2, x1:x2]
            # crop_mask = full_mask[y1:y2, x1:x2]
            # crop_img512 = cv2.resize(crop_img, (512,512), interpolation=cv2.INTER_LINEAR)
            # crop_mask512 = cv2.resize(crop_mask, (512,512), interpolation=cv2.INTER_NEAREST)

            # # draw boundary on crop
            # crop_bgr = cv2.cvtColor(crop_img512, cv2.COLOR_RGB2BGR)
            # contours, _ = cv2.findContours(crop_mask512, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            # cv2.drawContours(crop_bgr, contours, -1, (0,0,255), 2)
            # crop_boundary = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)

            # # crop masked image
            # crop_masked = crop_img512.copy()
            # crop_masked[crop_mask512 == 0] = 0

            # # init cropped dict
            # if obj_id not in video_dict_cropped.keys():
            #     # print(video_dict_cropped.keys())
            #     video_dict_cropped[obj_id] = {"image": [crop_img512], "mask": [crop_mask512], "boundary": [crop_boundary], "masked": [crop_masked]}

            # # append cropped frames
            # else:
            #     # print("added")
            #     video_dict_cropped[obj_id]["image"].append(crop_img512)
            #     video_dict_cropped[obj_id]["mask"].append(crop_mask512)
            #     video_dict_cropped[obj_id]["boundary"].append(crop_boundary)
            #     video_dict_cropped[obj_id]["masked"].append(crop_masked)
            # # print(f"object_{obj_id}")
            # # free CPU/GPU memory for this object/frame
            # # del full_mask, full_bgr, full_boundary, full_masked
            # # del crop_img, crop_mask, crop_img512, crop_mask512, crop_bgr, crop_boundary, crop_masked
            torch.cuda.empty_cache()
            # gc.collect()
            
    # print(video_dict_full)
    # after processing all frames, write out full‐res and cropped videos
    group_count_before_filter = len(video_dict_full)
    video_dict_full = {
        obj_id: streams
        for obj_id, streams in video_dict_full.items()
        if len(streams.get("image", [])) >= min_visible_frames
    }
    print(
        "VISUAL_PROMPT_GROUP_FILTER:",
        f"{group_count_before_filter} -> {len(video_dict_full)} groups",
    )
    # video_dict_cropped = {
    #     obj_id: streams
    #     for obj_id, streams in video_dict_cropped.items()
    #     if len(streams.get("image", [])) >= min_visible_frames
    # }
    for (streams_dict, subdir) in [
            (video_dict_full, "full_videos"),
            # (video_dict_cropped, "cropped_videos")
        ]:
        out_root = os.path.join(OUTPUT_ROOT, subdir)
        if os.path.isdir(out_root):
            shutil.rmtree(out_root)
        os.makedirs(out_root, exist_ok=True)
        for obj_id, streams in streams_dict.items():
            obj_folder = os.path.join(out_root, f"object_{obj_id}")
            
            os.makedirs(obj_folder, exist_ok=True)
            # individual streams
            for name in streams.keys():
                frames = streams[name]
                if not frames:
                    continue
                if name == "frame_id":
                    continue
                if name == "image" and "mask" in streams and streams["image"] and streams["mask"]:
                    # Paper-consistent evidence: uniformly choose eight unique
                    # valid frame-mask pairs, padding only when fewer than eight
                    # valid pairs exist.
                    top_k = 8
                    masks = streams["mask"]
                    images = streams["image"]
                    frame_ids = streams["frame_id"]
                    if len(images) == 0:
                        continue
                    unique_count = min(len(images), top_k)
                    selected_indices = np.linspace(
                        0, len(images) - 1, unique_count, dtype=int
                    ).tolist()
                    padding_positions = []
                    while len(selected_indices) < top_k:
                        selected_indices.append(
                            selected_indices[len(padding_positions) % unique_count]
                        )
                        padding_positions.append(len(selected_indices) - 1)
                    sel_imgs = [images[i] for i in selected_indices]
                    sel_msks = [masks[i] for i in selected_indices]
                    sel_frame_ids = [frame_ids[i] for i in selected_indices]
                    selection = {
                        "policy": "uniform_valid_sequence_8",
                        "valid_pair_count": len(images),
                        "selected_source_indices": selected_indices,
                        "selected_frame_ids": sel_frame_ids,
                        "padding_positions": padding_positions,
                        "image_sha256": [
                            hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
                            for x in sel_imgs
                        ],
                        "mask_sha256": [
                            hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
                            for x in sel_msks
                        ],
                    }
                    with open(
                        os.path.join(obj_folder, "selection_manifest.json"), "w"
                    ) as f:
                        json.dump(selection, f, indent=2, sort_keys=True)
                    # save top-k image video
                    topk_img_path = os.path.join(obj_folder, "topk_image.mp4")
                    with imageio.get_writer(topk_img_path, fps=5, codec="libx264") as w:
                        for fr in sel_imgs:
                            if fr.dtype != np.uint8:
                                fr = (fr * 255).clip(0, 255).astype(np.uint8)
                            w.append_data(fr)
                    print(
                        f"Saved {subdir}/{obj_id}/topk_image.mp4 "
                        f"(8 pairs, {unique_count} unique)"
                    )
                    # save top-k mask video
                    topk_mask_path = os.path.join(obj_folder, "topk_mask.mp4")
                    with imageio.get_writer(topk_mask_path, fps=5, codec="libx264") as w:
                        for fr in sel_msks:
                            if fr.dtype != np.uint8:
                                fr = (fr * 255).clip(0, 255).astype(np.uint8)
                            w.append_data(fr)
                    print(f"Saved {subdir}/{obj_id}/topk_mask.mp4")
                if not write_full_streams:
                    continue
                fps = min(5, len(frames))
                vid_path = os.path.join(obj_folder, f"{name}.mp4")
                writer = imageio.get_writer(vid_path, fps=fps, codec="libx264")
                for fr in frames:
                    if fr.dtype != np.uint8:
                        fr = (fr * 255).clip(0,255).astype(np.uint8)
                    writer.append_data(fr)
                writer.close()
                print(f"Saved {subdir}/{obj_id}/{name}.mp4")
            # combined image+masked side by side
            # imgs = streams["image"]
            # mskd = streams["masked"]
            # if imgs and mskd:
            #     combined_path = os.path.join(obj_folder, "image_masked.mp4")
            #     writer2 = imageio.get_writer(combined_path, fps=min(5,len(imgs)), codec="libx264")
            #     for im, mk in zip(imgs, mskd):
            #         im8 = (im*255).clip(0,255).astype(np.uint8) if im.dtype!=np.uint8 else im
            #         mk8 = (mk*255).clip(0,255).astype(np.uint8) if mk.dtype!=np.uint8 else mk
            #         concat = np.concatenate([im8, mk8], axis=1)
            #         writer2.append_data(concat)
            #     writer2.close()
            #     print(f"Saved {subdir}/{obj_id}/image_masked.mp4")
