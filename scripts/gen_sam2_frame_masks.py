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

import sys
sys.path.insert(0, PROJECT_ROOT)
from typing import Any, Dict, List, Optional, Tuple
import random
import cv2
import time
import numpy as np
from tqdm import tqdm, trange
import imageio
from scipy.interpolate import make_interp_spline
import matplotlib.pyplot as plt
from IPython.display import Video
from PIL import Image

import torch
import torch.profiler as profiler
import gc
import yaml

from src.config import cfg, update_argparser, update_config

from src.dataloader.data_pack import DataPack
from src.sparse_voxel_model import SparseVoxelModel
from src.cameras import MiniCam
from src.utils.image_utils import im_tensor2np, viz_tensordepth
from src.utils.activation_utils import shzero2rgb, rgb2shzero
from src.utils.octree_utils import level_2_vox_size, octpath_decoding, build_grid_pts_link
from src.utils.fuser_utils import Fuser, GroupFuser
from src.utils.camera_utils import interpolate_poses

import svraster_cuda

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

dataset_name = sys.argv[1]
data_source = sys.argv[2] if len(sys.argv) > 2 else "lerf"

sam2_config_path = (
    sys.argv[3]
    if len(sys.argv) > 3
    else os.environ.get(
        "SAM2_CONFIG",
        os.path.join(PROJECT_ROOT, "cfg", data_source, f"{dataset_name}_sam2.yaml"),
    )
)
sam2_defaults = {
    "seed": 30678,
    "points_per_side": 32,
    "points_per_batch": 256,
    "pred_iou_thresh": 0.7,
    "stability_score_thresh": 0.92,
    "stability_score_offset": 1.0,
    "crop_n_layers": 1,
    "box_nms_thresh": 0.3,
    "crop_n_points_downscale_factor": 2,
    "min_mask_region_area": 16,
    "use_m2m": False,
    "resume": False,
    "save_colored_preview": True,
    "save_individual_masks": False,
    "frame_names": None,
    "output_dir": None,
    "shard_index": 0,
    "num_shards": 1,
}
try:
    with open(sam2_config_path, "r") as fh:
        sam2_loaded = yaml.safe_load(fh) or {}
    if not isinstance(sam2_loaded, dict):
        raise TypeError("SAM2 config must contain a mapping")
except FileNotFoundError as exc:
    raise FileNotFoundError(
        f"Missing required SAM2 parameter file: {sam2_config_path}"
    ) from exc
unknown_sam2_keys = sorted(set(sam2_loaded) - set(sam2_defaults))
if unknown_sam2_keys:
    raise ValueError(f"Unsupported SAM2 config keys: {unknown_sam2_keys}")
sam2_params = {**sam2_defaults, **sam2_loaded}
if "SAM2_RESUME" in os.environ:
    sam2_params["resume"] = os.environ["SAM2_RESUME"].strip().lower() in {
        "1", "true", "yes", "on"
    }
print(f"SAM2 config: {sam2_config_path}")
print(f"SAM2 parameters: {sam2_params}")

from output_paths import scene_output_root
OUTPUT_ROOT = scene_output_root(PROJECT_ROOT, data_source, dataset_name)
print("OUTPUT_ROOT:", OUTPUT_ROOT)

# adaptor = 'clip'
# radio_model = torch.hub.load('NVlabs/RADIO', 'radio_model', version='radio_v2.5-b', progress=True, adaptor_names=adaptor)
# radio_model = radio_model.eval().cuda()
# for param in radio_model.parameters():
#     param.requires_grad = False

# radio_patch_size = radio_model.patch_size
# radio_dim = radio_model.model.embed_dim
# print('radio_dim', radio_dim)
# device = "cuda"
# from segment_anything import sam_model_registry, SamAutomaticMaskGenerator, SamPredictor

# # !wget https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth

# sam_checkpoint = os.path.join(PROJECT_ROOT, "pretrain","sam_vit_h_4b8939.pth")
# model_type = "vit_h"



# sam = sam_model_registry[model_type](checkpoint=sam_checkpoint)
# # sam.to(device=device)

# sam_predictor = SamPredictor(sam)

# # sam = sam_model_registry[model_type](checkpoint=sam_checkpoint)
# # sam.to(device=device)

# # mask_generator = SamAutomaticMaskGenerator(sam)

# mask_generator_2 = SamAutomaticMaskGenerator(
#     model=sam,
#     points_per_side=16,
#     pred_iou_thresh=0.5,
#     stability_score_thresh=0.92  # Requires open-cv to run post-processing
# )

import sam2
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
# from src.automatic_mask_generator_ours import SAM2AutomaticMaskGenerator
from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
import os
import cv2, os
import numpy as np
import imageio
import gc
import shutil
from pathlib import Path
SAM2_ROOT = Path(sam2.__file__).resolve().parent.parent

# sam2_checkpoint = SAM2_ROOT / "checkpoints" / "sam2.1_hiera_large.pt"
# model_cfg = SAM2_ROOT / "sam2" / "configs" / "sam2.1" / "sam2.1_hiera_l.yaml"

sam2_checkpoint = str(
    SAM2_ROOT / "checkpoints" / "sam2.1_hiera_large.pt"
)

model_cfg = "configs/sam2.1/sam2.1_hiera_l.yaml"

sam2_model = build_sam2(model_cfg, sam2_checkpoint, device=device, apply_postprocessing=True)
sam2_model.eval()

predictor = SAM2ImagePredictor(sam2_model)




def build_point_grid(n_per_side: int) -> np.ndarray:
    """Generates a 2D grid of points evenly spaced in [0,1]x[0,1]."""
    offset = 1 / (2 * n_per_side)
    points_one_side = np.linspace(offset, 1 - offset, n_per_side)
    points_x = np.tile(points_one_side[None, :], (n_per_side, 1))
    points_y = np.tile(points_one_side[:, None], (1, n_per_side))
    points = np.stack([points_x, points_y], axis=-1).reshape(-1, 2)
    return points


def build_all_layer_point_grids(
    n_per_side: int, n_layers: int, scale_per_layer: int
) -> List[np.ndarray]:
    """Generates point grids for all crop layers."""
    points_by_layer = []
    for i in range(n_layers + 1):
        n_points = int(n_per_side / (scale_per_layer**i))
        points_by_layer.append(build_point_grid(n_points))
    return points_by_layer

def compute_radio_input_resize(x):
    MAX_RES = 1024
    if x.shape[2] > x.shape[3]:
        target_h = MAX_RES
        target_w = round(MAX_RES * x.shape[3] / x.shape[2])
        target_w = 16 * (target_w // radio_patch_size + (target_w % radio_patch_size != 0))
    else:
        target_w = MAX_RES
        target_h = round(MAX_RES * x.shape[2] / x.shape[3])
        target_h = 16 * (target_h // radio_patch_size + (target_h % radio_patch_size != 0))
    x = torch.nn.functional.interpolate(x, size=(target_h, target_w), mode='bilinear', align_corners=False)
    return x

def compute_sam_input_resize(x):
    MAX_RES = 1024
    # if x.shape[2] > x.shape[3]:
    #     target_h = MAX_RES
    #     target_w = MAX_RES
    #     target_w = 16 * (target_w // radio_patch_size + (target_w % radio_patch_size != 0))
    # else:
    #     target_w = MAX_RES
    #     target_h = round(MAX_RES * x.shape[2] / x.shape[3])
    #     target_h = 16 * (target_h // radio_patch_size + (target_h % radio_patch_size != 0))
    x = torch.nn.functional.interpolate(x, size=(1024, 1024), mode='bilinear', align_corners=False)
    return x

def compute_radio_feat(x):
    x = x[None] # Add trailing batch dim
    x = x.cuda()
    x = compute_radio_input_resize(x)
    output = radio_model(x, feature_fmt='NCHW')
    # bb_summary, bb_features = output['backbone']
    clip_summary, clip_features = output['clip']
    features = clip_features
    # print(clip_features.shape)
    return features.squeeze(0)[:768]

def show_anns(anns):
    if len(anns) == 0:
        return
    sorted_anns = sorted(anns, key=(lambda x: x['area']), reverse=True)
    ax = plt.gca()
    ax.set_autoscale_on(False)

    img = np.ones((sorted_anns[0]['segmentation'].shape[0], sorted_anns[0]['segmentation'].shape[1], 4))
    img[:,:,3] = 0
    for ann in sorted_anns:
        m = ann['segmentation']
        color_mask = np.concatenate([np.random.random(3), [0.35]])
        img[m] = color_mask
    ax.imshow(img)

def set_seed(seed: int):
    # 1. Python built‑ins
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)

    # 2. NumPy
    np.random.seed(seed)

    # 3. Torch (CPU and CUDA)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # if you use multi‐GPU

    # 4. Enforce deterministic CuDNN (may slow you down)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    # In PyTorch ≥1.8 you can also:
    # torch.use_deterministic_algorithms(True)


set_seed(int(sam2_params["seed"]))

model_path = OUTPUT_ROOT
update_config(os.path.join(model_path, 'config.yaml'))

# Load data
print(cfg.data)
print(os.path.isdir(cfg.data['source_path']))
data_pack = DataPack(cfg.data, cfg.model.white_background)
tr_cams = data_pack.get_train_cameras()

# Load model
voxel_model = SparseVoxelModel(cfg.model)
loaded_iter = voxel_model.load_iteration()
ori_sh0 = voxel_model.sh0.data.clone()
ori_shs = voxel_model.shs.data.clone()
geo_grid_ori = voxel_model._geo_grid_pts.data.clone()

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




with torch.no_grad():
    
    # Compute voxel pooling
    pooling_pack = voxel_model.pooling_to_rate(tr_cams, max_rate=0.0)
    # pooling_pack = voxel_model.pooling_to_level(max_level=13)
    vox_center = pooling_pack['vox_center']
    invmap = pooling_pack['invmap']
    vox_size = pooling_pack['vox_size'].squeeze()
    # print(vox_center.shape)
    # print(invmap.shape)
    # print(invmap)
    # input()
    # print(f"Voxel pooling: {voxel_model.num_voxels} => {len(vox_center)}")
    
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
            vox_sizes=vox_size.squeeze())

    # try:
    #     feat_volume.load_from_previous(os.path.join(OUTPUT_ROOT, "feats/feature_volume_base.pt"))
    #     cnt = 1
    # except:
    #     cnt = 0
    
    cnt = 0

    # Run feature fusion
    # torch.manual_seed(9453)
    colors = torch.rand((2048, 3)).half().cuda()
    colors[0]*=0

    print(cnt)


    # for cam in tqdm(interp_cams[:]):
    max_class = 0
    min_mask = int(sam2_params["min_mask_region_area"])
    erode_kernel = 3
    erode_iter = 2
    overlap_merge = False
    overlap_threshold = 0.9
    post_process = False
    discover_new_area = 128.0
    new_object_grid = 32
    save_img = True
    second_round = False
    # for cam in tqdm((tr_cams[75:]+ tr_cams[:75])[::3]):
    mask_generator = SAM2AutomaticMaskGenerator(
            sam2_model,
            points_per_side=int(sam2_params["points_per_side"]),
            points_per_batch=int(sam2_params["points_per_batch"]),
            pred_iou_thresh=float(sam2_params["pred_iou_thresh"]),
            stability_score_thresh=float(sam2_params["stability_score_thresh"]),
            stability_score_offset=float(sam2_params["stability_score_offset"]),
            crop_n_layers=int(sam2_params["crop_n_layers"]),
            box_nms_thresh=float(sam2_params["box_nms_thresh"]),
            crop_n_points_downscale_factor=int(sam2_params["crop_n_points_downscale_factor"]),
            min_mask_region_area=min_mask,
            use_m2m=bool(sam2_params["use_m2m"]),
            )
    
    # mask_generator = SAM2AutomaticMaskGenerator(sam2_model)
    configured_output_dir = sam2_params.get("output_dir")
    out_dir = (
        os.path.abspath(os.path.join(PROJECT_ROOT, configured_output_dir))
        if configured_output_dir and not os.path.isabs(str(configured_output_dir))
        else str(configured_output_dir or os.path.join(OUTPUT_ROOT, "sam2_frame_masks_ours"))
    )
    if os.path.lexists(out_dir) and not bool(sam2_params.get("resume", False)):
        # Legacy workspaces may contain a symlink into another checkout.  Remove
        # only that link so regeneration stays self-contained in this project;
        # never recursively delete the linked target.
        if os.path.islink(out_dir):
            os.unlink(out_dir)
        elif os.path.isdir(out_dir):
            shutil.rmtree(out_dir)
        else:
            os.unlink(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    selected_names = sam2_params.get("frame_names")
    selected_cams = tr_cams if not selected_names else [cam for cam in tr_cams if cam.image_name in set(selected_names)]
    if selected_names and len(selected_cams) != len(set(selected_names)):
        found = {cam.image_name for cam in selected_cams}
        raise KeyError(f"Missing requested frames: {sorted(set(selected_names) - found)}")
    num_shards = int(sam2_params.get("num_shards", 1))
    shard_index = int(sam2_params.get("shard_index", 0))
    if num_shards < 1:
        raise ValueError(f"num_shards must be positive, got {num_shards}")
    if not 0 <= shard_index < num_shards:
        raise ValueError(
            f"shard_index must be in [0, {num_shards}), got {shard_index}"
        )
    selected_cams = selected_cams[shard_index::num_shards]
    print(
        f"Generating SAM2 masks for {len(selected_cams)} of {len(tr_cams)} "
        f"training frames (shard {shard_index + 1}/{num_shards})"
    )
    for cam in tqdm(selected_cams):
        mask_file = os.path.join(out_dir, f"{cam.image_name}.pt")
        if bool(sam2_params.get("resume", False)) and os.path.isfile(mask_file):
            continue
    # for cam in tqdm(interp_cams[::-5]):
        # image = image_ori.clone().cpu()
        image = cam.image.clone().cpu()
        overlapping_classes = set()
        
        # depth = render_pkg['depth'][0] / 0.5
        # image = cam.image
        H,W = image.shape[-2:]
        
        masks2 = mask_generator.generate((im_tensor2np(cam.image)))
        
        # view_idx = tr_cams.index(cam)
        # collect all masks into a tensor of shape (N_masks, H, W)
        mask_tensors = []
        for ann in masks2:
            seg = ann['segmentation']  # H×W numpy array
            mask_tensors.append(torch.from_numpy(seg))

        if mask_tensors:
            masks_stack = torch.stack(mask_tensors, dim=0)  # (N, H, W)
        else:
            masks_stack = torch.zeros((0, H, W), dtype=torch.uint8)

        # sort masks by area descending (large to small)
        if masks_stack.shape[0] > 0:
            # compute area of each mask
            print(masks_stack.shape)
            areas = masks_stack.view(masks_stack.shape[0], -1).sum(dim=1)
            # print(areas)
            # get indices that would sort areas descending
            sorted_indices = torch.argsort(areas, descending=True)
            # reorder masks_stack
            masks_stack = masks_stack[sorted_indices]
        # save combined masks as a .pt file per view
        torch.save(masks_stack, mask_file)
        # build a single colored segmentation image and save as PNG
        N = masks_stack.shape[0]
        label_map = np.zeros((H, W), dtype=np.int32)
        if N > 0:
            areas = masks_stack.reshape(N, -1).sum(dim=1)
            order = torch.argsort(areas, descending=True)  # draw small masks last to overwrite large ones
            for k in order.tolist():
                m = masks_stack[k].numpy().astype(bool)
                label_map[m] = k + 1  # 0 is background

        # rng = np.random.default_rng(9453)
        color_lut = np.random.random((N + 1, 3))
        color_lut[0] *= 0  # background is black
        colored = color_lut[label_map]  # (H, W, 3) uint8

        if bool(sam2_params["save_colored_preview"]):
            color_img_path = os.path.join(out_dir, f"{cam.image_name}_colored.png")
            cv2.imwrite(color_img_path, colored*255)

        # additionally save each mask as a binary PNG image
        if bool(sam2_params["save_individual_masks"]):
            for i, mask in enumerate(masks_stack):
                mask_np = mask.numpy()
                bin_img = (mask_np * 255).astype(np.uint8)  # scale to 0–255
                img_file = os.path.join(out_dir, f"{cam.image_name}_{i:03d}.png")
                cv2.imwrite(img_file, bin_img)
        torch.cuda.empty_cache()
        gc.collect()
