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

import shutil
import sys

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
import json

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")



dataset_name = sys.argv[1]
data_source = (sys.argv[2] if len(sys.argv) > 2 else "lerf")

from output_paths import scene_output_root
OUTPUT_ROOT = scene_output_root(PROJECT_ROOT, data_source, dataset_name)
print("OUTPUT_ROOT:", OUTPUT_ROOT)

model_path = OUTPUT_ROOT
update_config(os.path.join(model_path, 'config.yaml'))
caption_file = os.path.join(OUTPUT_ROOT, 'qwen_refined_captions', 'all_captions.txt')
# caption_file = os.path.join(OUTPUT_ROOT, 'all_captions_dam', 'all_caption_dam.txt')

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
group_captions = {}
with open(caption_file, 'r') as f:
    for line in f:
        if ':' in line:
            gid, caption = line.strip().split(':', 1)
            gid = gid.replace('object_', '')
            group_captions[gid.strip()] = caption.strip()


def is_retrievable_caption(caption):
    normalized = " ".join(str(caption).strip().lower().split())
    if not normalized:
        return False
    return not normalized.startswith(
        (
            "invalid masked region",
            "masked region is not a valid object",
        )
    )

# Build scene map: one node per group with center (position) and caption (description)
scene_nodes = []
group_keys = list(groups.objects.keys())

for gid in group_keys:
    gid_t = torch.tensor(gid, device=ids.device, dtype=ids.dtype)
    mask = (ids == gid_t)
    if mask.any():
        voxels = vox_center[mask].float()
        centroid = voxels.mean(dim=0)
        nearest_idx = ((voxels - centroid) ** 2).sum(dim=1).argmin()
        center = voxels[nearest_idx]
    else:
        continue
    if not is_retrievable_caption(group_captions.get(str(gid), "")):
        continue
    node = {

        "id": int(gid),
        "position": center.detach().cpu().tolist(),
        "caption": group_captions.get(str(gid), ""),
    }
    print(node)
    scene_nodes.append(node)

scene_map = {"nodes": scene_nodes}
scene_map_path = os.path.join(OUTPUT_ROOT, "scene_map.json")
with open(scene_map_path, "w") as f:
    json.dump(scene_map, f, indent=2)

print(f"Scene map saved to {scene_map_path} with {len(scene_nodes)} nodes.")
