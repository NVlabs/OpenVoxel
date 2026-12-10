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
from IPython.display import Image, Video

import torch
import torch.profiler as profiler
import torch.nn.functional as F
import gc
torch._dynamo.config.capture_scalar_outputs = True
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

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

dataset_name = sys.argv[1]

dataset_source = sys.argv[2] if len(sys.argv) > 2 else "lerf"
grouping_config_path = (
    sys.argv[3]
    if len(sys.argv) > 3
    else os.environ.get(
        "GROUPING_CONFIG",
        os.path.join(PROJECT_ROOT, "cfg", dataset_source, f"{dataset_name}.yaml"),
    )
)

from output_paths import scene_output_root
OUTPUT_ROOT = scene_output_root(PROJECT_ROOT, dataset_source, dataset_name)
print("OUTPUT_ROOT:", OUTPUT_ROOT)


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
from src.automatic_mask_generator_ours import SAM2AutomaticMaskGenerator

import os as _os
import gc as _gc

from pathlib import Path
SAM2_ROOT = Path(sam2.__file__).resolve().parent.parent

sam2_checkpoint = str(
    SAM2_ROOT / "checkpoints" / "sam2.1_hiera_large.pt"
)

model_cfg = "configs/sam2.1/sam2.1_hiera_l.yaml"
# model_cfg = SAM2_ROOT / "sam2" / "configs" / "sam2.1" / "sam2.1_hiera_l.yaml"

sam2_model = build_sam2(model_cfg, sam2_checkpoint, device=device, apply_postprocessing=False)
sam2_model.eval()

predictor = SAM2ImagePredictor(sam2_model)


### bg_removal
from PIL import Image
from skimage import io
# import torch
# import torch.nn.functional as F
import torchvision.transforms as transforms
# RMBG is an optional, user-managed integration, disabled by default.
RMBG_ENABLED = os.environ.get("OPENVOXEL_ENABLE_RMBG", "0") == "1"
bg_remove_model = None
if RMBG_ENABLED:
    rmbg_model_path = os.path.abspath(os.path.expanduser(
        os.environ.get("RMBG_MODEL_PATH") or os.path.join(PROJECT_ROOT, "third_party", "RMBG-2.0")
    ))
    if not os.path.isdir(rmbg_model_path) or not os.path.isfile(os.path.join(rmbg_model_path, "config.json")):
        raise FileNotFoundError(
            f"Optional RMBG model was not found at {rmbg_model_path}. "
            "Follow the user-managed RMBG setup instructions in README.md and set RMBG_MODEL_PATH."
        )
    from transformers import AutoModelForImageSegmentation
    bg_remove_model = AutoModelForImageSegmentation.from_pretrained(
        rmbg_model_path, trust_remote_code=True, local_files_only=True
    )
else:
    print("RMBG background removal is disabled. Set OPENVOXEL_ENABLE_RMBG=1 and RMBG_MODEL_PATH to enable it.")
def preprocess_image(im: np.ndarray, model_input_size: list) -> torch.Tensor:
    if len(im.shape) < 3:
        im = im[:, :, np.newaxis]
    # orig_im_size=im.shape[0:2]
    im_tensor = torch.tensor(im, dtype=torch.float32).permute(2,0,1)
    im_tensor = F.interpolate(torch.unsqueeze(im_tensor,0), size=model_input_size, mode='bilinear')
    image = torch.divide(im_tensor,255.0)
    image = normalize(image,[0.5,0.5,0.5],[1.0,1.0,1.0])
    return image

def postprocess_image(result: torch.Tensor, im_size: list)-> np.ndarray:
    result = torch.squeeze(F.interpolate(result, size=im_size, mode='bilinear') ,0)
    ma = torch.max(result)
    mi = torch.min(result)
    result = (result-mi)/(ma-mi)
    im_array = (result*255).permute(1,2,0).cpu().data.numpy().astype(np.uint8)
    im_array = np.squeeze(im_array)
    return im_array

image_size = (1024, 1024)
transform_image = transforms.Compose([
    transforms.Resize(image_size),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])




# model_input_size = [1024, 1024]
if RMBG_ENABLED:
    bg_remove_model.to(device)
    bg_remove_model.eval()
# input()
def run_rmbg(image):
    image = transforms.ToPILImage()(image)
    # orig_im = orig_im.to(device)
    # prepare input
    input_images = transform_image(image).unsqueeze(0).to(device)
    with torch.no_grad():
        # time_start = time.time()
        preds = bg_remove_model(input_images)[-1].sigmoid().cpu()
        # time_end = time.time()
        # print(f"RMBG time: {time_end - time_start:.4f}s")
        # input()
    pred = preds[0].squeeze()
    orig_w, orig_h = image.size
    pred = F.interpolate(
        pred.unsqueeze(0).unsqueeze(0),
        size=(orig_h, orig_w),
        mode='bilinear',
        align_corners=False
    ).squeeze(0).squeeze(0)
    return pred





def torch_erode(img: torch.Tensor, kernel_size: int = 3, iterations: int = 1) -> torch.Tensor:
    """
    PyTorch version of cv2.erode.
    
    Args:
        img: torch.Tensor of shape (N, C, H, W), values in [0, 255] or [0,1].
        kernel_size: size of the structuring element (square).
        iterations: number of erosion iterations.

    Returns:
        Eroded image (torch.Tensor).
    """
    pad = kernel_size // 2
    x = img.clone()

    for _ in range(iterations):
        # erosion = min filter → negate, max pool, negate back
        x = -F.max_pool2d(-x, kernel_size, stride=1, padding=pad)

    return x

def render_voxel_vote(voxel_model, voxel_vote, cam):
    with torch.no_grad():
        rend_pack = voxel_model.render(cam, color_mode=voxel_vote, output_T=True)
    pix_alpha = (1 - rend_pack['T'])
    rend_vote = rend_pack['color'] / pix_alpha.clamp_min(1e-2)
    return rend_vote


def compute_mask_anchor(maskidx, rend_vote, min_variance=1e-6):
    # Compute mask mean and variance

    # Input
    #   maskidx:    ([N], [N], [N])
    #   rend_vote:  [3, H, W]
    # Output
    #  centroid: [N, 3]
    bi, yi, xi = maskidx
    # print(bi.max())
    n_mask = bi[-1].item() + 1
    pix_vote = rend_vote.moveaxis(0,-1)[yi.long(), xi.long()]
    # torch.where visits the mask dimension in order. Reduce each contiguous
    # segment directly so overlapping CUDA writes cannot reorder its sum.
    counts = torch.bincount(bi, minlength=n_mask)
    votes = pix_vote.double()
    denom = counts.clamp_min(1).unsqueeze(1)
    mask_anchor = (torch.segment_reduce(votes, "sum", lengths=counts) / denom).float()
    mask_anchor_sq = (torch.segment_reduce(votes.square(), "sum", lengths=counts) / denom).float()
    mask_variance = mask_anchor_sq.sum(1) - mask_anchor.square().sum(1)
    mask_variance = mask_variance.unsqueeze(1).clamp_min(min_variance)
    return mask_anchor, mask_variance


def reuse_mask_anchors(mask_anchor, mask_variance, mask_id, anchor_history):
    """Reuse anchors by semantic mask ID, independent of current mask order."""
    for pos, object_id in enumerate(mask_id.view(-1).tolist()):
        object_id = int(object_id)
        if object_id in anchor_history:
            old_anchor, old_variance = anchor_history[object_id]
            mask_anchor[pos] = old_anchor
            mask_variance[pos] = old_variance
        else:
            anchor_history[object_id] = (
                mask_anchor[pos].detach().clone(),
                mask_variance[pos].detach().clone(),
            )
    return mask_anchor, mask_variance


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

# Example
set_seed(9453)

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


example_dir = f"example_{dataset_name}"
if os.path.isdir(example_dir):
    shutil.rmtree(example_dir)
os.makedirs(example_dir, exist_ok=True)
# os.makedirs("example_"+dataset_name, exist_ok=True)
# print(voxel_model.vox_size.max()/voxel_model.vox_size.min())
# input()
all_time_start = time.time()
with torch.no_grad():
    
    # Compute voxel pooling
    pooling_pack = voxel_model.pooling_to_rate(tr_cams, max_rate=0.0)
    # pooling_pack = voxel_model.pooling_to_level(max_level=13)
    vox_center = pooling_pack['vox_center']
    invmap = pooling_pack['invmap']
    # print(voxel_model.octpath.shape)
    # print(voxel_model.octpath.argsort(0))
    vox_sort_idx = voxel_model.octpath.squeeze().argsort()
    
    # input()
    # print(argsorted(voxel_model.octpath_decoded[:,3].unique().cpu().numpy()))
    # print(vox_center.shape)
    # print(invmap.shape)
    # print(invmap)
    # input()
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
    
    # try:
    #     feat_volume.load_from_previous(os.path.join(OUTPUT_ROOT, "feats/feature_volume_base.pt"))
    #     cnt = 1
    # except:
    #     cnt = 0
    
    cnt = 0

    # Run feature fusion
    # torch.manual_seed(9453)
    def hsv_to_rgb_torch(h, s, v):
        # h, s, v: [N] in [0,1]
        h = h % 1.0
        i = torch.floor(h * 6)
        f = h * 6 - i
        i = i.long()
        p = v * (1 - s)
        q = v * (1 - f * s)
        t = v * (1 - (1 - f) * s)
        combos = torch.stack([
            torch.stack([v, t, p], dim=-1),
            torch.stack([q, v, p], dim=-1),
            torch.stack([p, v, t], dim=-1),
            torch.stack([p, q, v], dim=-1),
            torch.stack([t, p, v], dim=-1),
            torch.stack([v, p, q], dim=-1),
        ], dim=0)  # [6, N, 3]
        idx = torch.arange(h.shape[0], device=h.device)
        rgb = combos.permute(1, 0, 2)[idx, i]  # [N, 3]
        return rgb

    def build_distinct_colors(n, device='cuda', dtype=torch.float16):
        # Distribute hues using golden-ratio to maximize separation, and cycle S/V
        inv_phi = (5 ** 0.5 - 1) / 2  # 1/phi ≈ 0.618
        idx = torch.arange(n, device=device, dtype=torch.float32)
        h = torch.remainder(idx * inv_phi, 1.0)
        s_levels = torch.tensor([0.90, 0.75, 0.85, 0.65], device=device, dtype=torch.float32)
        v_levels = torch.tensor([0.95, 0.85, 0.80, 0.70], device=device, dtype=torch.float32)
        s = s_levels[(idx.long() // 1) % len(s_levels)]
        v = v_levels[(idx.long() // 1 + 2) % len(v_levels)]
        rgb = hsv_to_rgb_torch(h, s, v).clamp_(0, 1)
        return rgb.to(dtype)

    colors = build_distinct_colors(2048, device='cuda', dtype=torch.float16)
    colors[0]*=0

    print(cnt)
    start_frame = 0
    end_frame = len(tr_cams)


    # for cam in tqdm(interp_cams[:]):
    import yaml
    default_param_cfg = grouping_config_path
    # default_param_cfg = os.path.join(PROJECT_ROOT, "cfg", dataset_source, "{}.yaml".format("figurines"))

    defaults = {
        "max_class": 0,
        "min_mask": 4,
        "erode_kernel": 3,
        "erode_iter": 1,
        "initial_erode_kernel": None,
        "initial_erode_iter": None,
        "adaptive_erode_area_threshold": 0,
        "adaptive_erode_small_iter": None,
        "adaptive_erode_fill_ratio_below": None,
        "adaptive_erode_compact_area_threshold": 0,
        "adaptive_erode_compact_fill_ratio_above": None,
        "overlap_merge": True,
        "overlap_threshold": 0.99,
        "post_process": True,
        "post_process_neighbor": 50,
        "post_process_window": 1000,
        "post_process_round": 2,
        "discover_new_area": 256.0,
        "new_object_grid": 32,
        "new_object_max_occupied_fraction": 0.0,
        "save_img": False,
        "save_img_round_2": True,
        "prompt_from_previous": False,
        "map_auto_sam": True,
        "round_2_fusion": True,
        "merge_iou_threshold": 0.7,
        "sam_prompt_pos": 5,
        "sam_prompt_neg": 5,
        "sam_neg_policy": "near",
        "sam_bg_value": -1.0,
        "exclude_depth_thr": 1.0,
        "exclude_far_depth": False,
        "exclude_bg": True,
        "first_round_tolerance": 1.0,
        "second_round_tolerance": 1.0,
        "skip_view": 2,
        "prompt_sam_step": 3,
        "min_iou_for_selection": 0.2,
        "denoise_level": 1.0,
        "assignment_distance_voxels": None,
        "assignment_min_weight_ratio": None,
        "start_frame": 0,
        "end_frame": None,
        "stop_after_grouping": False,
        "reuse_frame_cache": True,
        "sam2_mask_dir": None,
        "seed": 9453,
    }

    def _load_param_tree(path, seen=None):
        path = os.path.abspath(path)
        seen = set() if seen is None else seen
        if path in seen:
            raise ValueError(f"Cyclic grouping config inheritance at {path}")
        seen.add(path)
        with open(path, "r") as fh:
            values = yaml.safe_load(fh) or {}
        if not isinstance(values, dict):
            raise TypeError(f"Parameter yaml {path} must contain a dict")
        base_config = values.pop("_base", None)
        if not base_config:
            return values
        base_path = base_config if os.path.isabs(base_config) else os.path.join(PROJECT_ROOT, base_config)
        return {**_load_param_tree(base_path, seen), **values}

    loaded_params = _load_param_tree(default_param_cfg)
    unknown_grouping_keys = sorted(set(loaded_params) - set(defaults))
    if unknown_grouping_keys:
        raise ValueError(f"Unsupported grouping config keys: {unknown_grouping_keys}")
    print(f"Loaded parameters from {default_param_cfg}: {loaded_params}")

    params = {**defaults, **loaded_params}

    max_class = params["max_class"]
    min_mask = params["min_mask"]
    erode_kernel = params["erode_kernel"]
    erode_iter = params["erode_iter"]
    initial_erode_kernel = params["initial_erode_kernel"]
    initial_erode_iter = params["initial_erode_iter"]
    adaptive_erode_area_threshold = int(params["adaptive_erode_area_threshold"])
    adaptive_erode_small_iter = params["adaptive_erode_small_iter"]
    adaptive_erode_fill_ratio_below = params["adaptive_erode_fill_ratio_below"]
    adaptive_erode_compact_area_threshold = int(params["adaptive_erode_compact_area_threshold"])
    adaptive_erode_compact_fill_ratio_above = params["adaptive_erode_compact_fill_ratio_above"]

    def erosion_iterations(mask, default_iter=None) -> int:
        default_iter = int(erode_iter if default_iter is None else default_iter)
        mask_np = np.asarray(mask).astype(bool)
        area = int(mask_np.sum())
        use_small_iter = adaptive_erode_area_threshold > 0 and area < adaptive_erode_area_threshold
        if area > 0 and (adaptive_erode_fill_ratio_below is not None or adaptive_erode_compact_fill_ratio_above is not None):
            ys, xs = np.nonzero(mask_np)
            bbox_area = int((ys.max() - ys.min() + 1) * (xs.max() - xs.min() + 1))
            fill_ratio = area / max(1, bbox_area)
            use_small_iter |= adaptive_erode_fill_ratio_below is not None and fill_ratio < float(adaptive_erode_fill_ratio_below)
            use_small_iter |= (
                adaptive_erode_compact_fill_ratio_above is not None
                and adaptive_erode_compact_area_threshold > 0
                and area < adaptive_erode_compact_area_threshold
                and fill_ratio > float(adaptive_erode_compact_fill_ratio_above)
            )
        if use_small_iter:
            return int(adaptive_erode_small_iter if adaptive_erode_small_iter is not None else default_iter)
        return default_iter
    overlap_merge = params["overlap_merge"]
    overlap_threshold = params["overlap_threshold"]
    post_process = params["post_process"]
    post_process_neighbor = params["post_process_neighbor"]
    post_process_window = params["post_process_window"]
    post_process_round = params["post_process_round"]
    discover_new_area = params["discover_new_area"]
    new_object_grid = params["new_object_grid"]
    new_object_max_occupied_fraction = float(params["new_object_max_occupied_fraction"])
    save_img = params["save_img"]
    save_img_round_2 = params["save_img_round_2"]
    prompt_from_previous = params["prompt_from_previous"]
    map_auto_sam = params["map_auto_sam"]
    round_2_fusion = params["round_2_fusion"]
    merge_iou_threshold = params["merge_iou_threshold"]
    sam_prompt_pos = params["sam_prompt_pos"]
    sam_prompt_neg = params["sam_prompt_neg"]
    sam_neg_policy = params["sam_neg_policy"]
    sam_bg_value = params["sam_bg_value"]
    exclude_depth_thr = params["exclude_depth_thr"]
    exclude_far_depth = params["exclude_far_depth"]
    exclude_bg = params["exclude_bg"]
    first_round_tolerance = params["first_round_tolerance"]
    second_round_tolerance = params["second_round_tolerance"]
    skip_view = params["skip_view"]
    prompt_sam_step = params["prompt_sam_step"]
    min_iou_for_selection = params["min_iou_for_selection"]
    denoise_level = params["denoise_level"]
    assignment_distance_voxels = params["assignment_distance_voxels"]
    assignment_min_weight_ratio = params["assignment_min_weight_ratio"]
    start_frame = params["start_frame"]
    end_frame = len(tr_cams) if params["end_frame"] is None else int(params["end_frame"])
    reuse_frame_cache = params["reuse_frame_cache"]
    grouping_seed = int(params["seed"])
    set_seed(grouping_seed)
    print(f"Grouping seed: {grouping_seed}")
    # print(merge_iou_threshold)
    # input()

    merge_list = []
    anchor_history = {}

    # for cam in tqdm((tr_cams[75:]+ tr_cams[:75])[::3]):
    # for cam in tqdm(tr_cams[1:250:-3]):
    for cam in tqdm(tr_cams[start_frame:end_frame][::skip_view]):

        if (200 >= cnt > 0) and (cnt)  % prompt_sam_step == 0:
            prompt_from_previous = True
        else:
            prompt_from_previous = False

        
    # for cam in tqdm(interp_cams[::5]):
        time_start_all = time.time()
        voxel_model.active_sh_degree = ori_active_sh_degree
        voxel_model.sh0.data = ori_sh0.clone()
        voxel_model.shs.data = ori_shs.clone()
        # print(ori_active_sh_degree)
        # print(voxel_model.active_sh_degree)
        # input()

    # for cam in tqdm(interp_cams[::-5]):
        frame_cache_path = os.path.join(
            OUTPUT_ROOT, "grouping_frame_cache", f"{cam.image_name}.pt"
        )
        frame_cache = None
        if reuse_frame_cache and os.path.isfile(frame_cache_path):
            frame_cache = torch.load(frame_cache_path, map_location="cpu")
            depth = frame_cache["depth"].to("cuda")
        if frame_cache is None or "hit_vox_id" not in frame_cache:
            render_pkg = voxel_model.render(
                cam, color_mode='dontcare', output_depth=True, output_T=True
            )
            if frame_cache is None:
                depth = render_pkg['depth'][0] / (1 - render_pkg['T'][0]).clamp_min(1e-6)
            hit_vox_id = render_pkg["hit_vox_id"]
        else:
            hit_vox_id = frame_cache["hit_vox_id"].to("cuda")
        # Build a 0/1 mask using the median depth: 0 for deeper-than-median (background), 1 for others (foreground)
        depth_flat = depth.view(-1)
        valid = torch.isfinite(depth_flat) & (depth_flat > 0)
        median_depth = depth_flat[valid].median() if valid.any() else depth_flat.median()
        depth_thr = (median_depth - (depth_flat[valid]).min())*exclude_depth_thr + (depth_flat[valid]).min()
        # print(depth_thr)
        # input()
        depth_thr = median_depth
        depth_fg_mask = (depth <= depth_thr).to(torch.uint8)
        depth_fg_mask[~torch.isfinite(depth)] = 0  # treat invalid depths as background
        if exclude_far_depth == False:
            depth_fg_mask = torch.ones_like(depth_fg_mask)  # disable depth mask
        image_ori = cam.image.to(depth.device)
        # image = image_ori.clone().cpu()
        image = cam.image.clone().cpu()
        if RMBG_ENABLED:
            bg_mask = run_rmbg(image) > 0.5
        else:
            bg_mask = torch.ones(image.shape[-2:], dtype=torch.bool, device=image.device)
        # print(bg_mask)
        if save_img==True:  # close astype
            # Save background mask as binary PNG (0/255)
            bg_dir = os.path.join(OUTPUT_ROOT, "bg_masks")
            os.makedirs(bg_dir, exist_ok=True)
            bg_mask_u8 = (bg_mask.numpy().astype(np.uint8) * 255)
            cv2.imwrite(os.path.join(bg_dir, f"{cam.image_name}.png"), bg_mask_u8)
        # input()

        if exclude_bg==False:
            bg_mask = torch.ones_like(bg_mask).to(torch.uint8)  # disable bg removal
        depth_fg_mask = depth_fg_mask & bg_mask.to(depth_fg_mask.device)
        overlapping_classes = set()
        
        # depth = render_pkg['depth'][0] / 0.5
        # image = cam.image
        H,W = image.shape[-2:]
        # print(H,W)
        # input()
        # H,W = cam.image.shape[-2:]
        # seg_path = os.path.join(cfg.data['source_path'], "label_from_deva/Annotations",cam.image_name+".png")
        sam2_mask_dir = params["sam2_mask_dir"]
        if sam2_mask_dir is None:
            sam2_mask_dir = os.path.join(OUTPUT_ROOT, "sam2_frame_masks_ours")
        elif not os.path.isabs(sam2_mask_dir):
            sam2_mask_dir = os.path.join(PROJECT_ROOT, sam2_mask_dir)
        pre_process_mask_name = os.path.join(sam2_mask_dir, cam.image_name+".pt")
        if cnt == 0:
            # print(H,W)
            mask_id=[]
            if os.path.isfile(pre_process_mask_name):
                masks = torch.load(pre_process_mask_name)
                new_masks = []
                segmentation_mask = torch.zeros((H, W), device='cuda').int()
                for i in range(len(masks)):
                    mask_area = masks[i].numpy() & depth_fg_mask.cpu().numpy().astype(bool)
                    if mask_area.sum() < min_mask:
                        continue
                    # erode the predicted mask by 5 pixels before assigning labels
                    first_kernel = erode_kernel if initial_erode_kernel is None else int(initial_erode_kernel)
                    kernel = np.ones((first_kernel, first_kernel), np.uint8)
                    mask_area = (mask_area.astype(np.uint8))
                    first_iter = erode_iter if initial_erode_iter is None else initial_erode_iter
                    mask_area = cv2.erode(mask_area, kernel, iterations=erosion_iterations(mask_area, first_iter)).astype(bool)
                    # segmentation_mask[(masks2[i]['segmentation']).nonzero()] = i + 1
                    segmentation_mask[mask_area] = i + 1
                    mask_id.append(i+1)
                    new_masks.append(torch.from_numpy(mask_area.astype(np.uint8)))
                if not new_masks:
                    continue
                masks = torch.stack(new_masks,0).to(torch.bool)
                # segmentation_mask = cv2.imread(seg_path, cv2.IMREAD_GRAYSCALE)
                max_class = segmentation_mask.max().item()
                torch.cuda.empty_cache()
                # del masks2
            else:
                mask_generator = SAM2AutomaticMaskGenerator(sam2_model,
                points_per_side=32,
                points_per_batch=256,
                pred_iou_thresh=0.7,
                stability_score_thresh=0.92,
                stability_score_offset=0.7,
                crop_n_layers=1,
                box_nms_thresh=0.7,
                crop_n_points_downscale_factor=2,
                # min_mask_region_area=32,
                min_mask_region_area=min_mask,
                # use_m2m=True,
                )
                masks = mask_generator.generate(im_tensor2np(image))
                if not masks:
                    continue
                segmentation_mask = torch.zeros((H, W), device='cuda').int()
                for i in range(len(masks)):
                    mask_area = masks[i]['segmentation']
                    # erode the predicted mask by 5 pixels before assigning labels
                    first_kernel = erode_kernel if initial_erode_kernel is None else int(initial_erode_kernel)
                    kernel = np.ones((first_kernel, first_kernel), np.uint8)
                    mask_area = (mask_area.astype(np.uint8))
                    first_iter = erode_iter if initial_erode_iter is None else initial_erode_iter
                    mask_area = cv2.erode(mask_area, kernel, iterations=erosion_iterations(mask_area, first_iter)).astype(bool)
                    # segmentation_mask[(masks2[i]['segmentation']).nonzero()] = i + 1
                    segmentation_mask[mask_area] = i + 1
                    mask_id.append(i+1)
                # segmentation_mask = cv2.imread(seg_path, cv2.IMREAD_GRAYSCALE)
                max_class = segmentation_mask.max().item()
                masks = torch.stack([torch.from_numpy(m['segmentation']) for m in masks],0)
                torch.cuda.empty_cache()
        else:
            # image = ((image.unsqueeze(0)).squeeze()*255.0).permute(1,2,0).int().numpy().astype(np.uint8)
            object_centers = torch.cat([obj['center'].unsqueeze(0) for obj in feat_volume.groups.objects.values()],0).float().cuda()
            object_vars = torch.tensor([obj['radius'] for obj in feat_volume.groups.objects.values()]).float().cuda()

            # print(object_vars.min())
            # object_ids = torch.tensor([obj_id for obj_id in feat_volume.groups.objects.keys()], device='cuda')
            new_voxel_positions = feat_volume.feature
            vote_weight = feat_volume.center_weight
            # print(new_voxel_positions.max(), new_voxel_positions.min())
            # print(vote_weight.max(), vote_weight.min())
            # print(object_vars.shape)
            # print(object_centers.shape)
            # input()
            valid = vote_weight.squeeze(1) > 0
            voxel_vote_view_i = (new_voxel_positions / vote_weight.clamp_min(1e-20)).float()
            # Find the nearest object center for each new position
            # OOM-safe nearest-center computation (replaces full torch.cdist)
            num_vox = voxel_vote_view_i.shape[0]
            num_centers = object_centers.shape[0]
            # Heuristic chunk size to keep (chunk_size * num_centers) manageable
            # Adjust the target (e.g. 2_000_000) if still high memory usage.
            target_elems = 10_000_000
            chunk_size = max(1, target_elems // max(1, num_centers))
            chunk_size = min(chunk_size, num_vox)
            centers = object_centers
            centers_norm = (centers ** 2).sum(1)  # (C,)
            object_ids = torch.empty(num_vox, dtype=torch.long, device=voxel_vote_view_i.device)
            distances = torch.empty(num_vox, dtype=torch.float16, device=voxel_vote_view_i.device)
            for start in range(0, num_vox, chunk_size):
                end = min(start + chunk_size, num_vox)
                pts = voxel_vote_view_i[start:end]
                # ||a-b||^2 = ||a||^2 + ||b||^2 - 2 a·b
                pts_norm = (pts ** 2).sum(1, keepdim=True)               # (B,1)
                d2 = pts_norm - 2 * pts @ centers.T + centers_norm       # (B,C)
                object_ids[start:end] = d2.argmin(dim=1)
                distances[start:end] = d2.min(dim=1).values.sqrt()
            # normalized_distance (kept for reference)
            
            
            # input()
            # if 0 in feat_volume.groups.objects.keys():
            #     object_ids[distances.min(dim=1).values > 5 * finest_vox_size] = 0
            #     mask_zero = (feat_volume.feature == 0).all(dim=1)
            #     object_ids[mask_zero] = 0
                # object_ids += 1
            

           

            # # preserve points around depth
            object_ids = torch.tensor(list(feat_volume.groups.objects.keys()), device='cuda')[object_ids]
            object_ids[distances > voxel_model.vox_size.squeeze()] = 0
            mask_zero = (new_voxel_positions == 0).all(dim=1)
            object_ids[mask_zero] = 0

            seg_vox_id = hit_vox_id
            if seg_vox_id.shape != (H, W):
                # The native-resolution ID rasterizer is unstable for large
                # voxel grids. Reuse the stable supersampled render and
                # downsample IDs with nearest-neighbor semantics.
                seg_vox_id = F.interpolate(
                    seg_vox_id[None, None].float(), size=(H, W), mode='nearest'
                )[0, 0].to(hit_vox_id.dtype)
            HW = seg_vox_id.shape        
            
            palette = (object_ids[invmap])   
            img_seg = palette[seg_vox_id.view(-1)].view(HW[0], HW[1])
            img_seg[seg_vox_id == -1] = 0
            occupied = (img_seg > 0)  
                            # fancy‐index → H×W×3 uint8 RGB map
            # print(img_seg)
            if save_img==True:
                seg_colors = colors[img_seg]
                # print(seg_colors.shape)
                # Save seg_colors as a PNG image
                seg_colors_np = (seg_colors.float().cpu().numpy() * 255).astype(np.uint8)
                seg_colors_np = seg_colors_np.reshape(HW[0], HW[1], 3)
                save_dir = os.path.join("example_"+dataset_name, "seg_colors_png")
                os.makedirs(save_dir, exist_ok=True)
                cv2.imwrite(os.path.join(save_dir, f"seg_colors_{cnt}.png"), cv2.cvtColor(seg_colors_np, cv2.COLOR_RGB2BGR))

            # print(projected_object_centers.max(1), projected_object_centers.max(0))
            unique_ids = torch.unique(img_seg)
            nonzero_ids = unique_ids[unique_ids != 0]
            # nonzero_ids, _ = torch.sort(nonzero_ids)
            separated_masks = (img_seg.unsqueeze(0) == nonzero_ids[:, None, None])  # B x H x W (bool)
            
            time_start = time.time()
            # Compute bounding boxes (x_min, y_min, x_max, y_max) for each mask in separated_masks (B,H,W)
            if separated_masks.numel() == 0:
                mask_bboxes = torch.empty((0, 4), dtype=torch.long, device=separated_masks.device)
            else:
                B, H, W = separated_masks.shape
                # X projection
                x_any = separated_masks.any(dim=1)  # (B, W)
                x_idx = torch.arange(W, device=separated_masks.device).unsqueeze(0).expand(B, -1)
                x_min = torch.where(x_any, x_idx, torch.full_like(x_idx, W)).amin(dim=1)
                x_max = torch.where(x_any, x_idx, torch.full_like(x_idx, -1)).amax(dim=1)
                # Y projection
                y_any = separated_masks.any(dim=2)  # (B, H)
                y_idx = torch.arange(H, device=separated_masks.device).unsqueeze(0).expand(B, -1)
                y_min = torch.where(y_any, y_idx, torch.full_like(y_idx, H)).amin(dim=1)
                y_max = torch.where(y_any, y_idx, torch.full_like(y_idx, -1)).amax(dim=1)
                # stack boxes then enlarge by 10% (5% per side) and clamp to image bounds
                wh = torch.stack([
                    (x_max - x_min + 1).float(),
                    (y_max - y_min + 1).float()
                ], dim=1)  # (B,2) -> (w,h)
                pad = 0.0 * wh  # 5% per side

                x_min_f = (x_min.float() - pad[:, 0]).floor().clamp(0, W - 1)
                y_min_f = (y_min.float() - pad[:, 1]).floor().clamp(0, H - 1)
                x_max_f = (x_max.float() + pad[:, 0]).ceil().clamp(0, W - 1)
                y_max_f = (y_max.float() + pad[:, 1]).ceil().clamp(0, H - 1)

                mask_bboxes = torch.stack([x_min_f, y_min_f, x_max_f, y_max_f], dim=1).to(torch.long)
            print(f"Till BBox computation time: {time.time() - time_start_all:.5f}s for {len(mask_bboxes)} boxes")
            # If integer masks are preferred:
            # separated_masks = separated_masks.to(torch.uint8)
            # print(separated_masks)
            # Denoise each mask (morphological close + small speck removal) and build visualization
            #

            time_start = time.time()
            if separated_masks.numel() == 0:
                # No projected group to lift for this camera.
                continue

            else:
                from_previous = True
                proc = []
                ids = []
                boxes = []
                kernel_ones = torch.ones(1, 1, 3, 3, device=separated_masks.device)
                for i, m in enumerate(separated_masks):  # (H,W) bool
                    # Remove small connected components first
                    min_cc_area = min_mask*4
                    # Keep only connected components with area >= min_cc_area, then proceed with cleaning, and skip the old "largest only" logic
                    comp_np = m.detach().to(torch.uint8).cpu().numpy()
                    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(comp_np, connectivity=8)

                    keep_np = np.zeros_like(comp_np, dtype=np.uint8)
                    if num_labels > 1:
                        for lbl in range(1, num_labels):
                            if stats[lbl, cv2.CC_STAT_AREA] >= min_cc_area:
                                keep_np[labels == lbl] = 1

                    m[:] = torch.from_numpy(keep_np.astype(bool)).to(m.device)

                    if not m.any():
                        continue

                    x = m.float().unsqueeze(0).unsqueeze(0)                # 1×1×H×W
                    x = F.max_pool2d(x, 3, 1, 1)                           # dilate
                    x = -F.max_pool2d(-x, 3, 1, 1)                         # erode (closing)
                    neigh = F.conv2d(x, kernel_ones, padding=1)            # neighbor count
                    cleaned = (x > 0.5) & (neigh >= 3)
                    # print(cleaned.shape)
                    # input()
                    # cleaned = torch_erode(cleaned.float(), kernel_size=erode_kernel, iterations=erode_iter).bool()                     # keep pixels w/ >=3 neighbors
                    if cleaned.nonzero().sum() > 0:
                        proc.append(cleaned.squeeze(0).squeeze(0).bool())
                        ids.append(nonzero_ids[i])
                        boxes.append(mask_bboxes[i])
                    continue
                    if m.any():
                        comp_np = m.detach().to(torch.uint8).cpu().numpy()
                        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(comp_np, connectivity=8)
                        keep_mask = np.zeros_like(comp_np, dtype=bool)
                        if num_labels > 1:  # at least one foreground component (label 1..)
                            largest_lbl = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])  # skip background (0)
                            keep_mask[labels == largest_lbl] = True
                            if keep_mask.sum() < min_mask*4:
                                # If largest component is too small, skip this mask entirely
                                keep_mask[:] = False
                        m[:] = torch.from_numpy(keep_mask).to(m.device)
                    x = m.float().unsqueeze(0).unsqueeze(0)                # 1×1×H×W
                    x = F.max_pool2d(x, 3, 1, 1)                           # dilate
                    x = -F.max_pool2d(-x, 3, 1, 1)                         # erode (closing)
                    neigh = F.conv2d(x, kernel_ones, padding=1)            # neighbor count
                    cleaned = (x > 0.5) & (neigh >= 3)                     # keep pixels w/ >=3 neighbors
                    # cleaned = m.float().unsqueeze(0).unsqueeze(0)                # 1×1×H×W
                    if cleaned.nonzero().sum() > 0:
                        proc.append(cleaned.squeeze(0).squeeze(0).bool())
                        ids.append(nonzero_ids[i])
                        boxes.append(mask_bboxes[i])
                if len(proc) == 0:
                    from_previous = False
                    continue
                clean_masks = torch.stack(proc, 0)
                clean_masks_bin = clean_masks.clone()
                boxes = torch.stack(boxes, 0)

                if prompt_from_previous == True:
                    # Compute per‑mask centers (x,y)
                    centers = []
                    id_list = []
                    for midx in range(len(clean_masks)):
                        # print(clean_masks[midx].shape)
                        # input()
                        mask_prompt_input = clean_masks[midx]
                        # mask_prompt_input = torch_erode(mask_prompt_input.unsqueeze(0).unsqueeze(0).float(), kernel_size=3, iterations=3).squeeze()
                        # print(mask_prompt_input.shape)
                        # input()
                        ys, xs = torch.where(mask_prompt_input)
                        if xs.numel() == 0:
                            continue
                        # Compute mean of mask pixel coordinates and append the nearest actual pixel to that mean
                        x_mean = xs.float().mean()
                        y_mean = ys.float().mean()
                        coords = torch.stack([xs.float(), ys.float()], dim=1)  # (N,2) as (x,y)
                        mean_xy = torch.stack([x_mean, y_mean])
                        idx_closest = ((coords - mean_xy) ** 2).sum(dim=1).argmin()
                        nearest_pixel = coords[idx_closest]  # (x,y) of nearest existing pixel
                        centers.append(nearest_pixel)
                        id_list.append(ids[midx])
                    prompt_points = []
                    prompt_labels = []
                    # Sample n positive points per mask and m negative points from other masks
                    n_pos = sam_prompt_pos  # number of positive points per mask
                    m_neg = sam_prompt_neg  # number of negative points per mask (from other masks)
                    # n_pos = 5  # number of positive points per mask
                    # m_neg = 5  # number of negative points per mask (from other masks)

                    B, H, W = clean_masks.shape
                    prompt_points_list = []
                    prompt_labels_list = []

                    # Precompute union of all masks once
                    union_all = clean_masks.any(dim=0)  # (H, W) bool

                    def choose_k(coords: torch.Tensor, k: int) -> torch.Tensor:
                        # coords: (N, 2) in (y, x)
                        n = coords.size(0)
                        if n == 0:
                            # fallback to zeros if no coords
                            return torch.zeros((k, 2), dtype=torch.long, device=coords.device)
                        if n >= k:
                            idx = torch.randperm(n, device=coords.device)[:k]
                            return coords[idx]
                        # repeat with replacement when not enough points
                        reps = (k + n - 1) // n
                        coords_rep = coords.repeat(reps, 1)
                        idx = torch.randperm(coords_rep.size(0), device=coords.device)[:k]
                        return coords_rep[idx]

                    for midx in range(B):
                        # Positive pool: current mask pixels
                        pos_coords = torch.nonzero(clean_masks[midx], as_tuple=False)  # (N_pos_pool, 2) [y, x]
                        pos_sample = choose_k(pos_coords, n_pos)
                        pos_xy = pos_sample[:, [1, 0]].to(torch.float32)  # -> (x, y)

                        # Negative points: choose from other masks' centers using mode: nearest | farthest | random
                        centers_xy = torch.stack(centers, 0).to(pos_xy.device).float()  # (B,2) [x,y]
                        # mode = os.environ.get('NEG_PROMPT_MODE', 'random').lower()
                        mode = sam_neg_policy.lower()
                        # print(f"Negative prompt mode: {mode}")
                        if centers_xy.size(0) >= 1:
                            all_idx = torch.arange(centers_xy.size(0), device=pos_xy.device)
                            other_idx = all_idx[all_idx != midx]

                            if other_idx.numel() == 0:
                                neg_xy = torch.zeros((m_neg, 2), dtype=torch.float32, device=pos_xy.device)
                            else:
                                if mode in ('near', 'nearest'):
                                    # pick m_neg nearest centers to current mask center
                                    curr = centers_xy[midx]  # (2,)
                                    d = torch.norm(centers_xy[other_idx] - curr.unsqueeze(0), dim=1)  # (N_other,)
                                    order = torch.argsort(d, descending=False)
                                    sel = other_idx[order]
                                elif mode in ('far', 'farthest', 'furthest'):
                                    # pick m_neg farthest centers from current mask center
                                    curr = centers_xy[midx]  # (2,)
                                    d = torch.norm(centers_xy[other_idx] - curr.unsqueeze(0), dim=1)  # (N_other,)
                                    order = torch.argsort(d, descending=True)
                                    sel = other_idx[order]
                                else:
                                    # random selection (previous default behavior)
                                    perm = torch.randperm(other_idx.numel(), device=pos_xy.device)
                                    sel = other_idx[perm]

                                # ensure exactly m_neg by truncating or repeating
                                if sel.numel() >= m_neg:
                                    sel = sel[:m_neg]
                                else:
                                    reps = (m_neg + sel.numel() - 1) // sel.numel()
                                    sel = sel.repeat(reps)[:m_neg]

                                neg_xy = centers_xy[sel]
                        else:
                            neg_xy = torch.zeros((m_neg, 2), dtype=torch.float32, device=pos_xy.device)

                        # Visualize positive (green) and negative (red) prompts for this mask
                        # save one image per mask
                        if save_img==True:
                            try:
                                vis_dir = os.path.join(f"example_{dataset_name}", "prompt_vis", f"frame_{cnt:04d}")
                                os.makedirs(vis_dir, exist_ok=True)

                                # base image: CHW torch -> HWC uint8 numpy (RGB)
                                img_np = (image.permute(1, 2, 0).numpy() * 255.0).clip(0, 255).astype(np.uint8).copy()

                                # helper: clamp to image bounds
                                def clamp_xy(xy, W, H):
                                    xy = xy.round().to(torch.long)
                                    xy[:, 0] = xy[:, 0].clamp_(0, W - 1)
                                    xy[:, 1] = xy[:, 1].clamp_(0, H - 1)
                                    return xy

                                H_img, W_img = img_np.shape[:2]
                                pos_xy_i = clamp_xy(pos_xy, W_img, H_img)  # (x,y)
                                neg_xy_i = clamp_xy(neg_xy, W_img, H_img)

                                # draw positives as filled green circles, negatives as red crosses
                                for p in pos_xy_i:
                                    cv2.circle(img_np, (int(p[0]), int(p[1])), 4, (0, 255, 0), -1)
                                for n in neg_xy_i:
                                    x, y = int(n[0]), int(n[1])
                                    size = 5
                                    cv2.line(img_np, (x - size, y - size), (x + size, y + size), (255, 0, 0), 2)
                                    cv2.line(img_np, (x - size, y + size), (x + size, y - size), (255, 0, 0), 2)

                                # filename includes mask index and its object id (if available)
                                mask_id_str = ""
                                if midx < len(id_list):
                                    try:
                                        mask_id_str = f"_id_{int(id_list[midx].item())}"
                                    except Exception:
                                        pass
                                out_path = os.path.join(vis_dir, f"mask_{midx:03d}{mask_id_str}.png")
                                cv2.imwrite(out_path, cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR))
                            except Exception as e:
                                print(f"Prompt visualization failed for mask {midx}: {e}")

                        # Assemble prompts and labels for this mask
                        pts = torch.cat([pos_xy, neg_xy], dim=0)  # (n_pos + m_neg, 2)
                        lbs = torch.cat([
                            torch.ones(n_pos, dtype=torch.long, device=pts.device),
                            torch.zeros(m_neg, dtype=torch.long, device=pts.device)
                        ], dim=0)  # (n_pos + m_neg,)

                        prompt_points_list.append(pts)
                        prompt_labels_list.append(lbs)

                    prompt_points = torch.stack(prompt_points_list, dim=0)  # (B, n_pos + m_neg, 2)
                    prompt_labels = torch.stack(prompt_labels_list, dim=0)  # (B, n_pos + m_neg)
                    
                    
                    projected_object_centers = torch.stack(centers, 0).to(img_seg.device)  # N×2
                    ids = torch.stack(id_list).to(img_seg.device).long()

                    # Colored preview
                    if save_img==True:
                        vis_color = torch.zeros(img_seg.shape[0], img_seg.shape[1], 3, device=img_seg.device, dtype=torch.float32)
                        for k, oid in enumerate(ids):
                            vis_color[clean_masks[k]] = colors[oid.long()].float()
                        preview_dir = os.path.join(f"example_{dataset_name}", "denoised_masks")
                        os.makedirs(preview_dir, exist_ok=True)
                        vis_np = (vis_color.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
                        cv2.imwrite(os.path.join(preview_dir, f"frame_{cnt:04d}.png"), cv2.cvtColor(vis_np, cv2.COLOR_RGB2BGR))
                    time_end = time.time()
                    print(f"Till point prompt processing time: {time.time() - time_start_all:.5f}s, from previous: {from_previous}, #final masks: {len(nonzero_ids)}")
                    if 'clean_masks' in locals() and isinstance(clean_masks, torch.Tensor) and clean_masks.numel() > 0:
                        # Hyperparameter for background value (default 0.0).
                        # Priority: cfg.model.mask_bg_value -> cfg.mask_bg_value -> env MASK_BG_VALUE -> 0.0
                        bg_value = sam_bg_value
                        try:
                            if hasattr(cfg, 'model') and hasattr(cfg.model, 'mask_bg_value'):
                                bg_value = float(cfg.model.mask_bg_value)
                            elif hasattr(cfg, 'mask_bg_value'):
                                bg_value = float(cfg.mask_bg_value)
                        except Exception:
                            pass
                        try:
                            if 'MASK_BG_VALUE' in _os.environ:
                                bg_value = float(_os.environ['MASK_BG_VALUE'])
                        except Exception:
                            pass

                        # Build per-mask maps:
                        # +20 for own mask, -20 for union of other masks, bg_value for background (no mask)
                        cm = clean_masks.to(torch.bool)                             # (N,H,W) bool
                        union = cm.any(dim=0)                                       # (H,W) bool
                        others = union.unsqueeze(0).expand_as(cm) & (~cm)           # (N,H,W) bool

                        maps = torch.full(cm.shape, float(bg_value),
                                        dtype=torch.float32, device=cm.device)   # init with bg_value
                        maps = torch.where(cm, torch.tensor(20.0, device=cm.device),
                                        torch.where(others, torch.tensor(-20.0, device=cm.device), maps))
                        clean_masks = maps

                        # Save visualization of clean_masks with three colors:
                        # 20 -> green, -20 -> red, background (bg_value) -> blue
                        if save_img==True:
                            try:
                                save_dir = os.path.join(f"example_{dataset_name}", "clean_masks_maps", f"frame_{cnt:04d}")
                                os.makedirs(save_dir, exist_ok=True)
                                N, Hm, Wm = clean_masks.shape
                                for k in range(N):
                                    m_np = clean_masks[k].detach().cpu().numpy()
                                    vis = np.zeros((Hm, Wm, 3), dtype=np.uint8)          # BGR
                                    pos_mask = np.isclose(m_np, 20.0)
                                    neg_mask = np.isclose(m_np, -20.0)
                                    bg_mask  = ~(pos_mask | neg_mask)                    # background (bg_value)
                                    vis[pos_mask] = (0, 255, 0)                          # green
                                    vis[neg_mask] = (0, 0, 255)                          # red
                                    vis[bg_mask]  = (255, 0, 0)                          # blue
                                    fname = f"mask_{k:03d}.png"
                                    cv2.imwrite(os.path.join(save_dir, fname), vis)
                            except Exception as e:
                                print(f"Failed to save clean_masks visualization: {e}")

                    if 'clean_masks' in locals() and clean_masks.numel() > 0:
                        mask_input = F.interpolate(
                            clean_masks.float().unsqueeze(1),  # (N,1,H,W)
                            size=(256, 256),
                            mode='nearest'  # use nearest to preserve -20/0/20 values,
                        ).cpu().numpy().astype(np.float32)
                        if save_img == True:
                            try:
                                out_dir = os.path.join(f"example_{dataset_name}", "clean_masks_maps_interpolated", f"frame_{cnt:04d}")
                                os.makedirs(out_dir, exist_ok=True)
                                # mask_input: (N,1,256,256) float32 after bilinear
                                min_v, max_v = -5.0, 5.0  # keep a consistent range with original map values
                                N = mask_input.shape[0]
                                for k in range(N):
                                    m = mask_input[k, 0]  # (256,256)
                                    norm = np.clip((m - min_v) / (max_v - min_v), 0.0, 1.0)
                                    img8 = (norm * 255).astype(np.uint8)
                                    color = cv2.applyColorMap(img8, cv2.COLORMAP_TURBO)  # colored visualization
                                    cv2.imwrite(os.path.join(out_dir, f"mask_{k:03d}.png"), color)
                            except Exception as e:
                                print(f"Failed to save interpolated masks: {e}")
                            
                    else:
                        mask_input = None
                    print(f"Till mask prompt generation time: {time.time() - time_start_all:.5f}s for {len(prompt_points)} prompts")
                    # print(clean_masks.device)
                    # print(prompt_points.shape, prompt_labels.shape)
                    # print(mask_input.shape if mask_input is not None else None)
                    # input()

                    # print(image.shape)
                    # input()

                    # Convert image from RGB to BGR (CHW -> CHW by channel swap)
                    # image = image[[2, 1, 0], ...]
                    time_start = time.time()
                    predictor.set_image(im_tensor2np(image.clone().unsqueeze(0)))

                    masks, score, _ = predictor.predict(
                        point_coords=prompt_points.cpu().numpy(),
                        point_labels=prompt_labels.cpu().numpy(),
                        # point_coords=None,
                        # point_labels=None,
                        # mask_input = previous_masks.unsqueeze(1).cpu().numpy(),
                        mask_input=mask_input,
                        box = boxes.unsqueeze(1).cpu().numpy(),
                        multimask_output=False,
                        # normalize_coords=True
                        )
                    print(masks.shape)
                    # Compute pairwise IoU between all predicted masks
                    def _compute_iou_matrix_np(msk_3d: np.ndarray) -> np.ndarray:
                        # msk_3d: (N, H, W) bool/0-1
                        n = msk_3d.shape[0]
                        if n == 0:
                            return np.zeros((0, 0), dtype=np.float32)
                        x = msk_3d.reshape(n, -1).astype(np.float32, copy=False)
                        areas = x.sum(axis=1, keepdims=True)                     # (N,1)
                        inter = x @ x.T                                          # (N,N)
                        union = areas + areas.T - inter
                        return inter / np.maximum(union, 1e-6)

                    m_np = np.asarray(masks.squeeze())
                    if m_np.dtype != np.bool_:
                        m_np = m_np > 0.5

                    iou_matrix = None
                    
                    if m_np.ndim == 3:
                        # (N, H, W)
                        iou_matrix = _compute_iou_matrix_np(m_np)
                        print("IoU matrix shape:", iou_matrix.shape)
                    elif m_np.ndim == 2:
                        # Single mask -> IoU is 1
                        iou_matrix = np.ones((1, 1), dtype=np.float32)
                        print("IoU matrix shape:", iou_matrix.shape)
                    else:
                        print("Unsupported masks shape for IoU:", m_np.shape)
                    # print(iou_matrix)
                    # Find pairs with IoU > 0.5 (exclude self-pairs, unique i<j)
                    # thr = float(os.environ.get("IOU_PAIR_THRESH", 0.5))

                    

                    thr = merge_iou_threshold
                    iou_pairs = []


                    if iou_matrix is not None:
                        if iou_matrix.size > 0:
                            m = iou_matrix.copy()
                            np.fill_diagonal(m, 0.0)
                            ii, jj = np.where(m > thr)
                            keep = ii < jj
                            for i_, j_ in zip(ii[keep], jj[keep]):
                                iou_pairs.append((int(i_), int(j_)))
                    
                    print(f"Pairs with IoU > {thr}:", iou_pairs)


                    # Compute directed overlap matrix: overlap[m,n] = |M_m ∩ M_n| / |M_m|
                    overlap_frac_matrix = None
                    try:
                        m_bin = np.asarray(m_np)
                        if m_bin.dtype != np.bool_:
                            m_bin = m_bin > 0.5
                        if m_bin.ndim == 3:
                            N = m_bin.shape[0]
                            flat = m_bin.reshape(N, -1).astype(np.float32, copy=False)  # (N, HW)
                            areas = flat.sum(axis=1, keepdims=True)                     # (N, 1)
                            inter = flat @ flat.T                                       # (N, N)
                            overlap_frac_matrix = inter / np.maximum(areas, 1e-6)       # (N, N), row-normalized
                        elif m_bin.ndim == 2:
                            # single mask: fully overlaps with itself
                            overlap_frac_matrix = np.ones((1, 1), dtype=np.float32)
                        else:
                            overlap_frac_matrix = np.zeros((0, 0), dtype=np.float32)
                    except Exception as e:
                        overlap_frac_matrix = None
                        print(f"Failed to compute overlap fraction matrix: {e}")
                    
                    # Find pairs (i, j) where directed overlap exceeds threshold in either direction
                    overlap_pairs = []
                    if overlap_frac_matrix is not None and overlap_frac_matrix.size > 0:
                        m = overlap_frac_matrix.copy()
                        np.fill_diagonal(m, 0.0)
                        cond = (m > overlap_threshold) | (m.T > overlap_threshold)
                        ii, jj = np.where(cond)
                        keep = ii < jj  # unique unordered pairs
                        for i_, j_ in zip(ii[keep], jj[keep]):
                            overlap_pairs.append((int(i_), int(j_)))
                    print(f"Pairs with overlap > {overlap_threshold}:", overlap_pairs)
                    # input()

                    # Merge these with IoU-based pairs
                    iou_pairs.extend(overlap_pairs)
                    # Accumulate high-IoU mask pairs into merge_dict using object ids
                    # Map mask indices -> object ids if available, then count co-occurrences
                    if iou_pairs:
                        try:
                            ids_cpu = ids.detach().to("cpu").view(-1).tolist() if isinstance(ids, torch.Tensor) else list(ids)
                        except Exception:
                            ids_cpu = None

                        for i, j in iou_pairs:
                            if ids_cpu is not None and i < len(ids_cpu) and j < len(ids_cpu):
                                a, b = int(ids_cpu[i]), int(ids_cpu[j])
                            else:
                                a, b = int(i), int(j)
                            # skip background/invalid
                            if a <= 0 or b <= 0 or a == b:
                                continue
                            key = (a, b) if a < b else (b, a)
                            merge_list.append(key)

                    # print(merge_list)
                    # input()
                    
                    print(f"SAM 2 inference time: {time.time() - time_start:.5f}s for {len(masks)} masks")
                    print(f"Till SAM 2 prediction time: {time.time() - time_start_all:.5f}s for {len(masks)} masks")
                    if save_img==True:
                        # Save raw SAM masks before any processing
                        out_dir = os.path.join(f"example_{dataset_name}", "sam2_raw_masks", f"frame_{cnt:04d}")
                        os.makedirs(out_dir, exist_ok=True)

                        m_np = masks
                        if isinstance(m_np, torch.Tensor):
                            m_np = m_np.detach().cpu().numpy()
                        else:
                            m_np = np.asarray(m_np)

                        def to_u8_mask(x: np.ndarray) -> np.ndarray:
                            x = x.astype(np.float32, copy=False)
                            return (x > 0.5).astype(np.uint8) * 255

                        def save_mask(arr: np.ndarray, name: str, s_val: Optional[float] = None):
                            fname = f"{name}.png" if s_val is None else f"{name}_score_{s_val:.3f}.png"
                            cv2.imwrite(os.path.join(out_dir, fname), to_u8_mask(arr))

                        # try to align scores to masks if shapes are compatible
                        try:
                            sc = np.asarray(score)
                        except Exception:
                            sc = None

                        if m_np.ndim == 4:
                            # (B, M, H, W): save each [b, m] separately
                            B, M, Hm, Wm = m_np.shape
                            for b in range(B):
                                for s in range(M):
                                    s_val = None
                                    if sc is not None and sc.shape[:2] == (B, M):
                                        s_val = float(sc[b, s])
                                    save_mask(m_np[b, s], f"b{b}_s{s}_mask", s_val)
                        elif m_np.ndim == 3:
                            # (K, H, W): save each k separately, try to infer 3-scale interleave via k % 3
                            K, Hm, Wm = m_np.shape
                            for i in range(K):
                                s_val = None
                                if sc is not None and sc.shape == (K,):
                                    s_val = float(sc[i])
                                if K % 3 == 0 and K >= 3:
                                    s = i % 3
                                    name = f"s{s}_mask_{i:04d}"
                                else:
                                    name = f"mask_{i:04d}"
                                save_mask(m_np[i], name, s_val)
                        elif m_np.ndim == 2:
                            s_val = None
                            if sc is not None and np.ndim(sc) == 0:
                                s_val = float(sc)
                            save_mask(m_np, "mask", s_val)
                        else:
                            # unknown layout, just dump array index along first axis if any
                            flat = np.reshape(m_np, (-1,) + m_np.shape[-2:])
                            for i, arr in enumerate(flat):
                                save_mask(arr, f"mask_{i:04d}")
                    
                    # print((masks.shape), score.shape)
                    # # input()
                    # order = torch.argsort(masks.sum(1, 2), descending=True)
                    # masks = masks[order]
                    # ids = ids[order]
                    # Choose one mask per prompt: biggest area, smallest area, or highest score
                    mode_env = os.environ.get('MASK_SELECT', 'score').lower()
                    if mode_env in ('largest', 'biggest', 'area'):
                        select_mode = 'biggest'
                    elif mode_env in ('smallest', 'tiny'):
                        select_mode = 'smallest'
                    else:
                        select_mode = 'score'

                    m_np = np.asarray(masks)
                    s_np = None
                    try:
                        s_np = np.asarray(score)
                    except Exception:
                        pass

                    if m_np.ndim == 4:
                        # (B, M, H, W)
                        B, M, Hm, Wm = m_np.shape
                        areas = m_np.astype(np.float32).reshape(B, M, -1).sum(-1)  # (B, M)
                        if select_mode == 'smallest':
                            pick = areas.argmin(axis=1)
                        elif select_mode == 'score' and s_np is not None and s_np.shape[:2] == (B, M):
                            pick = s_np.argmax(axis=1)
                        else:
                            pick = areas.argmax(axis=1)
                        masks = m_np[np.arange(B), pick]  # (B, H, W)
                    elif m_np.ndim == 3:
                        # (K, H, W). Try to infer B from number of prompts (len(ids))
                        K, Hm, Wm = m_np.shape
                        B = int(ids.shape[0]) if 'ids' in locals() else K
                        if K == B:
                            masks = m_np
                        elif K % B == 0:
                            M = K // B
                            m_r = m_np.reshape(B, M, Hm, Wm)
                            areas = m_r.astype(np.float32).reshape(B, M, -1).sum(-1)
                            sc = None
                            if s_np is not None:
                                if s_np.ndim == 2 and s_np.shape == (B, M):
                                    sc = s_np
                                elif s_np.ndim == 1 and s_np.shape[0] == K:
                                    sc = s_np.reshape(B, M)
                            if select_mode == 'smallest':
                                pick = areas.argmin(axis=1)
                            elif select_mode == 'score' and sc is not None:
                                pick = sc.argmax(axis=1)
                            else:
                                pick = areas.argmax(axis=1)
                            masks = m_r[np.arange(B), pick]
                        else:
                            # Fallback: truncate or pad to B
                            masks = m_np[:B]
                    else:
                        # Unexpected shape; leave as-is
                        pass

                    # Binarize

                    # Binarize and erode each mask
                    masks = (masks > 0.5).astype(np.uint8)
                    # kernel = np.ones((erode_kernel, erode_kernel), np.uint8)
                    # if masks.ndim == 3:
                    #     for i in range(masks.shape[0]):
                    #         masks[i] = cv2.erode(masks[i], kernel, iterations=erode_iter)
                    # else:
                    #     masks = cv2.erode(masks, kernel, iterations=erode_iter)
                    masks = masks.astype(bool)
                    masks = torch.from_numpy(masks).squeeze().view(-1,H,W)
                    # Combine SAM masks with clean_masks, prioritizing clean_masks
                    time_start = time.time()
                    if 'clean_masks' in locals() and isinstance(clean_masks, torch.Tensor) and clean_masks.numel() > 0:
                        cm = clean_masks_bin
                        # derive boolean positive region from clean_masks maps if needed
                        cm_bin = (cm > 0) if cm.dtype != torch.bool else cm
                        cm_bin = cm_bin.to(masks.device)

                        # align counts if mismatch
                        B = masks.shape[0]
                        # if cm_bin.shape[0] != B:
                        #     print(cm_bin.shape, masks.shape)
                        #     K = min(B, cm_bin.shape[0])
                        #     masks = masks[:K]
                        #     cm_bin = cm_bin[:K]
                        #     if 'ids' in locals():
                        #         ids = ids[:K]

                        # remove from SAM masks any pixel claimed by any clean mask (except its own),
                        # then union with its own clean mask
                        union_clean = cm_bin.any(dim=0)
                        refined = []
                        for i in range(cm_bin.shape[0]):
                            others = union_clean & (~cm_bin[i])
                            pred = masks[i] & (~others)
                            final_i = cm_bin[i] | pred
                            refined.append(final_i)
                        masks = torch.stack(refined, 0).to(torch.bool).to(masks.device)
                    mask_id = ids.cpu()
                    print("combine time: {:.4f}".format(time.time()-time_start))
                else:
                    masks = clean_masks_bin.to(torch.bool).cpu()
                    mask_id = torch.stack(ids).cpu()
                    ids = mask_id
                # find overlapped mask with sam auto mask
                if map_auto_sam==True and cnt!=0 and os.path.isfile(pre_process_mask_name):
                    sam_auto_masks = torch.load(pre_process_mask_name).to(masks.device)
                    # Mask SAM auto masks with foreground depth mask to ignore background
                    depth_mask = (depth_fg_mask > 0).to(sam_auto_masks.device)
                    if sam_auto_masks.dtype != torch.bool:
                        sam_auto_masks = sam_auto_masks > 0

                    # if sam_auto_masks.dim() == 2:
                    #     sam_auto_masks = sam_auto_masks & depth_mask
                    # else:
                    #     sam_auto_masks = sam_auto_masks & depth_mask.unsqueeze(0)
                    # print(sam_auto_masks.shape, masks.shape)
                    # input()
                    # Build semantic map from SAM auto masks
                    # sam_auto_masks: (N, H, W) bool/uint8. Sort by area (large->small) so smaller overwrite on top.
                    sam_auto_bin = (sam_auto_masks > 0).to(torch.bool)

                    if sam_auto_bin.ndim == 2:  # single mask edge case
                        sam_auto_bin = sam_auto_bin.unsqueeze(0)

                    areas = sam_auto_bin.flatten(1).sum(1)            # (N,)
                    order = torch.argsort(areas, descending=True)     # large → small
                    sam_auto_semantic_map = sam_auto_bin.new_zeros(sam_auto_bin.shape[-2:], dtype=torch.long)

                    for idx in order:  # draw large first so smaller overwrite overlaps
                        mask_bool = sam_auto_bin[idx]
                        if mask_bool.any():
                            sam_auto_semantic_map[mask_bool] = idx.item() + 1  # background=0, mask ids = original index+1
                    # print()
                    preserved_sam_auto_mask = []
                    preserved_sam_id = []
                    union_current_mask = masks.any(dim=0)  # (H, W) bool
                    print("union current mask", union_current_mask.sum().item())
                    # Efficient one-to-one IoU matching without allocating (B*A*H*W).
                    sam_ids = torch.unique(sam_auto_semantic_map)
                    sam_ids = sam_ids[sam_ids != 0]  # remove background
                    if sam_ids.numel() == 0 or masks.numel() == 0:
                        for i in range(len(masks)):
                            preserved_sam_auto_mask.append(masks[i].bool())
                            preserved_sam_id.append(ids[i])
                            if save_img==True:
                                print("no sam auto mask or no current mask")
                                save_dir = os.path.join(f"example_{dataset_name}", "current_masks_no_auto", f"frame_{cnt:04d}")
                                os.makedirs(save_dir, exist_ok=True)
                                for k in range(len(masks)):
                                    m_np = masks[k].detach().to("cpu").numpy().astype(np.uint8) * 255
                                    cv2.imwrite(os.path.join(save_dir, f"mask_{int(ids[k])}.png"), m_np)
                        
                    else:
                        auto_masks = (sam_auto_semantic_map.unsqueeze(0) == sam_ids.view(-1, 1, 1)).to(masks.device)  # (A,H,W)
                        B = masks.shape[0]
                        A = auto_masks.shape[0]

                        # Flatten (keep as uint8 to save memory). Convert once when needed.
                        masks_flat_u8 = masks.view(B, -1).to(torch.uint8)          # (B,HW)
                        auto_flat_u8  = auto_masks.view(A, -1).to(torch.uint8)     # (A,HW)

                        areas_m = masks_flat_u8.sum(dim=1).to(torch.float32).unsqueeze(1)  # (B,1)
                        areas_a = auto_flat_u8.sum(dim=1).to(torch.float32).unsqueeze(0)   # (1,A)

                        # Compute intersections chunked over B to limit peak memory.
                        intersections = torch.empty(B, A, device=masks.device, dtype=torch.float32)
                        chunk = 32  # adjust if memory still tight
                        auto_flat_f = auto_flat_u8.to(torch.float32)  # (A,HW)
                        for s in range(0, B, chunk):
                            e = min(s + chunk, B)
                            part = masks_flat_u8[s:e].to(torch.float32)          # (c,HW)
                            # (c,HW) @ (HW,A) -> (c,A)
                            intersections[s:e] = part @ auto_flat_f.t()

                        unions = areas_m + areas_a - intersections
                        iou_matrix = intersections / unions.clamp_min(1.0)

                        max_iou_vals, best_auto = iou_matrix.max(dim=1)  # (B,)
                        min_iou = min_iou_for_selection
                        matched_auto_id = best_auto.clone()
                        matched_auto_id[(max_iou_vals <= 0) | (max_iou_vals < min_iou)] = -1
                        # Extend matched_auto_id to include all auto masks with IoU >= merge_iou_threshold
                        # and merge them per current mask, resolving conflicts so each auto mask is used at most once.

                        # Threshold
                        thr = float(merge_iou_threshold)/3

                        # Ensure torch tensors
                        iou_t = iou_matrix  # (B, A) on device
                        B, A = iou_t.shape

                        # Build candidate sets per current mask: all auto masks with IoU >= thr
                        over_thr = (iou_t > 0) & (iou_t >= thr)  # (B, A)
                        candidates = []
                        for m in range(B):
                            idxs = torch.nonzero(over_thr[m], as_tuple=False).squeeze(1)
                            cand_m = set(idxs.tolist())
                            # print(cand_m)
                            candidates.append(cand_m)

                        # Always include the current best auto per mask into its candidate set
                        for m in range(B):
                            b = int(matched_auto_id[m].item())
                            if b >= 0:
                                candidates[m].add(b)

                        # Resolve conflicts: each auto mask can belong to only one current mask (with highest IoU)
                        auto_to_ms = {}
                        for m in range(B):
                            for a in candidates[m]:
                                auto_to_ms.setdefault(a, []).append(m)

                        for a, ms in auto_to_ms.items():
                            if len(ms) <= 1:
                                continue
                            vals = iou_t[ms, a]
                            keep_m = ms[int(torch.argmax(vals).item())]
                            for m in ms:
                                if m != keep_m:
                                    candidates[m].discard(a)

                        # Merge candidate auto masks per current mask into the chosen (best) index,
                        # and zero-out extra auto masks so they won't be added as new objects later.
                        extras_used = []
                        for m in range(B):
                            if not candidates[m]:
                                matched_auto_id[m] = -1
                                continue
                            ids_list = sorted(candidates[m])
                            b = int(matched_auto_id[m].item())
                            if b not in candidates[m]:
                                # The previous best may now belong to a different group.
                                b = ids_list[iou_t[m, ids_list].argmax().item()]
                                matched_auto_id[m] = b
                            merged_mask = auto_masks[ids_list[0]].clone()
                            for a in ids_list[1:]:
                                merged_mask |= auto_masks[a]

                            # Overwrite the best auto mask slot with the merged union
                            auto_masks[b] = merged_mask

                            # Record extras (all candidate indices except the base)
                            for a in ids_list:
                                if a != b:
                                    extras_used.append(a)

                        # Invalidate extra auto masks so they are not considered as new objects
                        if extras_used:
                            unique_extras = torch.tensor(sorted(set(extras_used)), device=auto_masks.device, dtype=torch.long)
                            auto_masks[unique_extras] = False

                        # Build final merged masks
                        for mi in range(B):
                            a_id = matched_auto_id[mi].item()
                            if a_id >= 0:
                                merged = auto_masks[a_id]
                                preserved_sam_auto_mask.append(merged)
                                preserved_sam_id.append(ids[mi])
                                if save_img==True:
                                    try:
                                      out_dir = os.path.join(f"example_{dataset_name}", "preserved_sam_auto_masks", f"frame_{cnt:04d}")
                                      os.makedirs(out_dir, exist_ok=True)
                                      mask_png = (merged.detach().to("cpu").numpy().astype(np.uint8)) * 255
                                      cv2.imwrite(os.path.join(out_dir, f"mask_{int(ids[mi])}.png"), mask_png)
                                    except Exception as e:
                                      print(f"Failed saving preserved SAM auto mask id {int(ids[mi])}: {e}")
                        if len(preserved_sam_auto_mask) > 0:
                            current_regions = torch.stack(
                                [m.to(torch.int32) for m in preserved_sam_auto_mask], dim=0
                            ).sum(0)  # per-pixel count of how many masks cover that pixel
                        else:
                            # fallback: no preserved masks; create empty region map
                            current_regions = torch.zeros_like(masks[0], dtype=torch.int32)
                        existing_ids = torch.tensor(preserved_sam_id, device=masks.device)
                        
                        for a_idx in range(A):
                            ### skip auto masks already matched to a current mask
                            # print(matched_auto_id)
                            if (matched_auto_id == a_idx).any():
                                continue
                            ### skip auto mask that the biggest connected component is too small
                            auto_m = auto_masks[a_idx].bool()
                            # Exclude regions already covered by current regions
                            # if 'current_regions' in locals():
                            #     auto_m = auto_m & (current_regions == 0)
                            # # Skip if nothing left after exclusion
                            # if not auto_m.any():
                            #     continue
                            # Keep only if the largest connected component is big enough
                            comp_np = auto_m.detach().cpu().numpy().astype(np.uint8)
                            num_labels, labels_cc, stats, _ = cv2.connectedComponentsWithStats(comp_np, connectivity=8)
                            if num_labels <= 1:
                                continue  # no foreground
                            # Skip if largest CC (excluding background) is too small
                            largest_area = stats[1:, cv2.CC_STAT_AREA].max()
                            min_cc_area = min_mask * 4  # same heuristic as earlier cleaning
                            if largest_area < min_cc_area:
                                continue
                            ### skip if have any overlap with union of current masks
                            # print((auto_m & occupied.cpu()).sum(), (auto_m.sum() * 0.005))
                            occupied_fraction = float((auto_m & occupied.cpu()).sum().item()) / max(1, int(auto_m.sum().item()))
                            if occupied_fraction > new_object_max_occupied_fraction:
                                continue
                            # Otherwise keep this auto mask as a new object

                            auto_m = auto_m & depth_mask
                            if not auto_m.any():
                                continue
                            preserved_sam_auto_mask.append(auto_m)
                            preserved_sam_id.append(max_class + 1)
                            max_class += 1
                    if not preserved_sam_auto_mask:
                        # No positive match and no eligible new group in this view.
                        continue
                    masks = torch.stack(preserved_sam_auto_mask, 0).to(torch.bool)
                    # Sort masks by area (descending) and reorder corresponding IDs
                    # if masks.numel() > 0:
                    #     areas = masks.sum(dim=(1, 2))
                    #     order = torch.argsort(areas, descending=True)
                    #     masks = masks[order]
                    #     preserved_sam_id = [preserved_sam_id[i] for i in order.tolist()]
                    mask_id = torch.Tensor(preserved_sam_id).long()
                    ids = mask_id





        if save_img==True:
            segmentation_mask = torch.zeros_like(image_ori[0]).long()

            seg_mask_ori = torch.zeros_like(image_ori[0]).long()
            
            areas = [np.count_nonzero(masks[i]) for i in range(len(mask_id))]
            # get a list of mask‐indices sorted by descending area (largest first)
            order = sorted(range(len(areas)), key=lambda i: areas[i], reverse=True)
            # paint each mask in that order into the torch segmentation tensor
            for i in order:
                # boolean mask for this object
                mask_t = masks[i].bool().to(segmentation_mask.device)
                # assign all True locations to this object's id
                segmentation_mask[mask_t] = mask_id[i]

        
        torch.cuda.empty_cache()



                
            
        if save_img==True:
            render_clscolor = torch.zeros((segmentation_mask.shape[0], segmentation_mask.shape[1], 3)).half()
            for i in range(len(colors)):
                
                # if i in overlapping_classes.keys():
                # choose the smallest ID in any overlapping group, or i if none
                # if cnt != 0:
                color_id = next((min(group) for group in overlapping_classes if i in group), i)
                try:
                    render_clscolor[segmentation_mask == i] = colors[color_id].cpu()
                except:
                    render_clscolor[segmentation_mask == i] = colors[i].cpu()
                
            fig, ax = plt.subplots(nrows=1, ncols=2, figsize=(10,4))
            ax[0].imshow(im_tensor2np(image_ori.cpu()))
            ax[1].imshow(render_clscolor.float().cpu().numpy())
            ax[0].axis('off')
            ax[1].axis('off')
            plt.savefig(os.path.join("example_"+dataset_name+"/spam_mask_{}.png".format(cnt)))
            plt.close()
        
        # print(masks.shape)
        mask_areas = masks.sum(dim=(1,2))
        sorted_indices = torch.argsort(mask_areas, descending=True)
        # Inverse permutation to map original indices -> positions in sorted order
        restore_indices = torch.empty_like(sorted_indices)
        restore_indices[sorted_indices] = torch.arange(sorted_indices.numel(), device=sorted_indices.device)
        # Example usage later to go back: original_order_masks = masks[restore_indices]
        # print(sorted_indices, restore_indices)
        # print((masks == (masks[sorted_indices])[restore_indices]).all())
        # input()
        masks = masks[sorted_indices].cuda()

        # Remove overlaps: for each pixel, keep only the last nonzero mask (smallest mask)
        # This will set all overlapping pixels in larger masks to False
        M, H, W = masks.shape
        mask_no_overlap = masks.clone()
        # time_start = time.time()
        

        for i in range(M-1):
            # Set pixels in mask[i] to False if any smaller mask covers them
            mask_no_overlap[i][masks[i+1:].any(dim=0)] = False
            local_erode_iter = erosion_iterations(masks[i].detach().cpu().numpy())
            mask_no_overlap[i] = torch_erode(mask_no_overlap[i].unsqueeze(0).unsqueeze(0).float(), kernel_size=erode_kernel, iterations=local_erode_iter).squeeze(0).squeeze(0).bool()
        # time_end = time.time()
        print("Till Pre‐lifting time: {:.4f}".format(time.time()-time_start_all))
        
          
        masks = mask_no_overlap[restore_indices]
        masks = masks.to('cuda')

        # Save per-frame masks and their corresponding mask IDs for later use
        # Structure saved: {'masks': (N,H,W) uint8 tensor, 'mask_id': (N,) long tensor}
        save_dir_masks = os.path.join(OUTPUT_ROOT, "lifted_frame_masks")
        if cnt == 0 and os.path.isdir(save_dir_masks):
            shutil.rmtree(save_dir_masks)
        os.makedirs(save_dir_masks, exist_ok=True)
        save_dir_cache = os.path.join(OUTPUT_ROOT, "grouping_frame_cache")
        if cnt == 0 and not reuse_frame_cache and os.path.isdir(save_dir_cache):
            shutil.rmtree(save_dir_cache)
        os.makedirs(save_dir_cache, exist_ok=True)

        # Ensure CPU + compact dtype
        # Keep only non-zero masks and their corresponding ids
        # Normalize shapes
        if masks.dim() == 2:
            masks = masks.unsqueeze(0)  # (1,H,W)
        if not torch.is_tensor(mask_id):
            mask_id = torch.tensor(mask_id, dtype=torch.long, device=masks.device)
        mask_id = mask_id.to(masks.device, dtype=torch.long)
        if mask_id.dim() == 0:
            mask_id = mask_id.unsqueeze(0)

        # Compute non-zero mask filter
        valid = masks.view(masks.shape[0], -1).any(dim=1)  # (M,)
        masks = masks[valid]
        mask_id = mask_id[valid]
        if mask_id.numel() == 0:
            continue
        masks_nz = masks
        mask_id_nz = mask_id #if valid.numel() > 0 else mask_id.new_zeros((0,), dtype=torch.long)
        

        # Ensure CPU + compact dtype
        _masks_to_save = masks_nz.detach().to(torch.uint8).cpu()
        _mask_ids_to_save = mask_id_nz.detach().to(torch.long).cpu()

        torch.save(
            {
                "masks": _masks_to_save,
                "mask_id": _mask_ids_to_save,
            },
            os.path.join(save_dir_masks, f"{cam.image_name}.pt")
        )

        
            


        
        maskidx = torch.where(masks)
        # print(masks.shape)
        # print(maskidx.shape)
        bi, yi, xi = maskidx
        # print(bi.shape, yi.shape, xi.shape)
        # Compute mask anchor
        voxel_vote = voxel_model.vox_center.clone()
        if frame_cache is not None:
            rend_vote = frame_cache["rend_vote"].to("cuda")
            if "hit_vox_id" not in frame_cache:
                frame_cache["hit_vox_id"] = hit_vox_id.detach().cpu()
                torch.save(frame_cache, frame_cache_path)
        else:
            rend_vote = render_voxel_vote(voxel_model, voxel_vote, cam)
            torch.save(
                {
                    "rend_vote": rend_vote.detach().cpu(),
                    "depth": depth.detach().cpu(),
                    "hit_vox_id": hit_vox_id.detach().cpu(),
                },
                os.path.join(save_dir_cache, f"{cam.image_name}.pt"),
            )
        # print(rend_vote.device)
        # print(bi.device, yi.device, xi.device)
        # print(rend_vote.shape)
        # time_start = time.time()
        mask_anchor, mask_variance = compute_mask_anchor(maskidx, rend_vote)
        mask_anchor, mask_variance = reuse_mask_anchors(
            mask_anchor, mask_variance, mask_id, anchor_history
        )

        # print(mask_anchor.shape, mask_variance.shape)
        # input()
        print("Till Anchor time: {:.4f}".format(time.time()-time_start_all))
        # Spread anchor value to pixels
        mu_view = torch.zeros([3, cam.image_height, cam.image_width], device="cuda")
        mu_view[:, yi, xi] = mask_anchor[bi].T  # Use average instead??
        mu_view_weight = torch.zeros([cam.image_height, cam.image_width], device="cuda")
        mu_view_weight[yi, xi] = 1     # Weighted by the rendered vote??
                                    # Weighted by variance??
        # mu_view_weight = mu_view_weight * cam.depth2normal(depth)[-1].squeeze(0) 
        dot = cam.depth2normal(depth,tol_cos=1, return_dot=True)[-1].squeeze(0)
        # print(dot.shape)
        mu_view_weight = mu_view_weight * dot.sum(0).norm()
        


        # Lift pixel values to voxels
        time_start = time.time()
        # The lift extension consumes several temporary CUDA tensors.  Keep
        # the call synchronous so their storage cannot be recycled while the
        # custom kernel is still running.
        weight, weighted_vote = voxel_model.lift_image(
            mu_view, mu_view_weight, cam, debug=True
        )
        weight, weighted_vote = weight/(vox_center.size(0)), weighted_vote/(vox_center.size(0))
        # print(weight.min(), weight.max(), weight.mean(), weight.std())
        # input()

        vox_to_depth = feat_volume.get_point_to_depth_distance(cam, depth, tolerance=first_round_tolerance).unsqueeze(1)
        # print(vox_to_depth.min(), vox_to_depth.max(), vox_to_depth.mean(), vox_to_depth.median())
        # print(vox_to_depth.shape)
        # print(weight.shape, weighted_vote.shape)
        # input()
        weight = weight * (1.0 / (1e-6 + vox_to_depth))
        weighted_vote = weighted_vote * (1.0 / (1e-6 + vox_to_depth))

        weight_threshold = weight.mean() / 5.0
        weight = torch.where(weight < weight_threshold, torch.zeros_like(weight), weight)
        vote_keep = (weight >= weight.mean() / 5.0).to(weighted_vote.dtype)
        weighted_vote = weighted_vote * vote_keep
        print("Till Lift time: {:.4f}".format(time.time()-time_start_all))

        # time_start = time.time()
        feat_volume.first_round_fusion(cam, depth, weighted_vote, weight, mask_anchor, mask_variance, mask_id)
        print("Till Fusion time: {:.4f}".format(time.time()-time_start_all))
        # input()
        # print(cam.depth2normal(depth)[-1].shape)
        # print(weight.shape, weighted_vote.shape)
        # print(weight.min(), weight.max(), weight.mean())

        valid = weight.squeeze(1) > 0
        voxel_vote_view_i = weighted_vote / weight.clamp_min(1e-20)

        # labels = torch.argmin(torch.cdist(voxel_vote_view_i, mask_anchor), dim=1)
        # labels[~valid] = -1

        # The result if with variance may be unexpected
        # Need to inspect if the variance is correct and if the probability model making sense
        labels = torch.argmin(torch.cdist(voxel_vote_view_i, mask_anchor).square(), dim=1)
        labels[~valid] = 0


        # Visualize
        vmin = voxel_vote_view_i[valid].quantile(0.05, dim=0)
        vmax = voxel_vote_view_i[valid].quantile(0.95, dim=0)
        viz = (voxel_vote_view_i - vmin) / (vmax - vmin)
        viz[~valid] = 0

        viz_hard = torch.rand([len(mask_anchor), 3], device="cuda")[labels]
        viz_hard[~valid] = 0

        voxel_model.active_sh_degree = 0
        if save_img==True:
            vid_lst = (np.array([0, 1, 2, 3, 5, 10, 30, 50, 100])) % len(tr_cams)
            for vid in vid_lst:
                with torch.no_grad():
                    voxel_model._sh0.data.copy_(rgb2shzero(viz))
                    soft_color = voxel_model.render(tr_cams[vid])['color']
                    # print(soft_color.shape, dot.shape)
                    voxel_model._sh0.data.copy_(rgb2shzero(viz_hard))
                    hard_color = voxel_model.render(tr_cams[vid])['color']

                fig, ax = plt.subplots(nrows=1, ncols=2, figsize=(8,4))
                ax[0].imshow(im_tensor2np(soft_color))
                ax[1].imshow(im_tensor2np(hard_color))
                ax[0].set_title('soft')
                ax[1].set_title('hard')
                ax[0].axis('off')
                ax[1].axis('off')
                # plt.show()
                # save the side‐by‐side render for this view
                save_dir = os.path.join(example_dir, f"view_{vid}")
                os.makedirs(save_dir, exist_ok=True)
                file_path = os.path.join(save_dir, f"{cam.image_name}_view{vid}.png")
                plt.savefig(file_path, bbox_inches="tight")
                plt.close(fig)

        
        


        max_class = max(feat_volume.groups.objects.keys())
        print(max_class)
        # del depth, render_pkg, segmentation_mask
        cnt += 1
        # time_start = time.time()
        torch.cuda.empty_cache()
        # print("torch clean cache time: {:.4f}".format(time.time()-time_start))
        gc.collect()
        # print("gc collect time: {:.4f}".format(time.time()-time_start))
        print("run frame time: {:.4f}".format(time.time()-time_start_all))
        # input()

    if cnt == 0:
        raise RuntimeError("No camera contributed a valid mask to grouping.")
    print('merge_list:', merge_list)
    # Build combined merge groups from merge_list into connected components.
    # Example: [(5,13), (13,65)] -> merge_list_combined = [(5,13,65)]
    pairs = []
    for p in merge_list:
        if isinstance(p, (list, tuple)) and len(p) == 2:
            a, b = int(p[0]), int(p[1])
            if a > 0 and b > 0 and a != b:
                pairs.append(tuple(sorted((a, b))))
    pairs = list(set(pairs))

    if not pairs:
        merge_list_combined = []
        print("merge_list_combined: [] (no merges)")
    else:
        class DSU:
            def __init__(self):
                self.parent = {}
            def find(self, x):
                if x not in self.parent:
                    self.parent[x] = x
                if self.parent[x] != x:
                    self.parent[x] = self.find(self.parent[x])
                return self.parent[x]
            def union(self, a, b):
                ra, rb = self.find(a), self.find(b)
                if ra != rb:
                    if ra < rb:
                        self.parent[rb] = ra
                    else:
                        self.parent[ra] = rb

        dsu = DSU()
        nodes = set()
        for a, b in pairs:
            dsu.union(a, b)
            nodes.add(a); nodes.add(b)

        comps = {}
        for x in nodes:
            r = dsu.find(x)
            comps.setdefault(r, []).append(x)

        merge_list_combined = []
        for members in comps.values():
            members_sorted = tuple(sorted(set(members)))
            if len(members_sorted) > 1:
                merge_list_combined.append(members_sorted)

        # Sort groups by their smallest id for stability
        merge_list_combined.sort(key=lambda g: (g[0], len(g), g))
        print("merge_list_combined:", merge_list_combined)
    # input()

    if round_2_fusion == True:
        del feat_volume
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
        cnt = 0
        existing_ids_all = []
        round_2_anchor_history = {}
        for cam in tqdm(tr_cams[start_frame:end_frame][::skip_view]):
            
            mask_path = os.path.join(OUTPUT_ROOT, "lifted_frame_masks", f"{cam.image_name}.pt")
            if not os.path.isfile(mask_path):
                print(f"Warning: lifted mask for frame {cam.image_name} not found, skipping.")
                continue
            time_start_all = time.time()
            mask_from_first_round = torch.load(os.path.join(OUTPUT_ROOT, "lifted_frame_masks", f"{cam.image_name}.pt"))
            masks = mask_from_first_round['masks'].to('cuda').bool()
            mask_id = mask_from_first_round['mask_id']
            frame_cache = torch.load(
                os.path.join(OUTPUT_ROOT, "grouping_frame_cache", f"{cam.image_name}.pt"),
                map_location="cpu",
            )
            rend_vote = frame_cache["rend_vote"].to("cuda")
            depth = frame_cache["depth"].to("cuda")
            # Reassign mask_id using merge_list_combined: map every id in a merged group to the group's smallest id
            id_remap = {}
            try:
                for grp in merge_list_combined:
                    if isinstance(grp, (list, tuple)) and len(grp) >= 2:
                        min_id = int(min(grp))
                        for gid in grp:
                            gid = int(gid)
                            if gid != min_id:
                                id_remap[gid] = min_id
            except Exception:
                id_remap = {}

            if id_remap:
                if torch.is_tensor(mask_id):
                    if mask_id.dim() == 0:
                        mask_id = mask_id.view(1)
                    mask_id = mask_id.to(dtype=torch.long)
                    for old, new in id_remap.items():
                        mask_id[mask_id == old] = new
                else:
                    # handle list/tuple/singleton
                    try:
                        seq = list(mask_id)
                    except Exception:
                        seq = [int(mask_id)]
                    mask_id = torch.tensor([id_remap.get(int(x), int(x)) for x in seq], dtype=torch.long)

            # Merge masks with identical ids (after remapping) by union to reduce count
            dev = masks.device
            if masks.dim() == 2:
                masks = masks.unsqueeze(0)

            # Normalize mask_id to tensor on same device for merging
            if not torch.is_tensor(mask_id):
                mask_id = torch.tensor(mask_id, dtype=torch.long, device=dev)
            else:
                mask_id = mask_id.to(dev, dtype=torch.long)
            mask_id = mask_id.view(-1)

            # Align lengths defensively
            K = min(masks.shape[0], mask_id.numel())
            masks = masks[:K]
            mask_id = mask_id[:K]

            # Compute unique ids and merge by OR per id
            uniq_ids, inv = torch.unique(mask_id, sorted=True, return_inverse=True)
            if uniq_ids.numel() < mask_id.numel():
                U, H, W = uniq_ids.numel(), masks.shape[-2], masks.shape[-1]
                merged = torch.zeros((U, H, W), dtype=torch.bool, device=dev)
                for i in range(U):
                    sel = (inv == i)
                    if sel.any():
                        merged[i] = masks[sel].any(dim=0)
                masks = merged
                mask_id = uniq_ids
            # Ensure mask_id is a tensor on the same device as masks for boolean indexing
            if not torch.is_tensor(mask_id):
                mask_id = torch.tensor(mask_id, dtype=torch.long, device=masks.device)
            else:
                mask_id = mask_id.to(masks.device, dtype=torch.long)
            if mask_id.dim() == 0:
                mask_id = mask_id.unsqueeze(0)

            if masks.dim() == 2:  # single mask edge case
                masks = masks.unsqueeze(0)
                # mask_id = mask_id.unsqueeze(0)
            valid_masks = masks.sum(dim=(1,2)) > 0
            # print(valid_masks.shape)
            # print(valid_masks)
            # input()
            masks = masks[valid_masks]
            mask_id = mask_id[valid_masks]
            if masks.numel() == 0:
                print(f"Warning: no valid lifted mask for frame {cam.image_name}, skipping.")
                continue
            

            # Determine which mask ids already appeared before (existing) vs new ones.
            # existing_ids_all is a running Python list of all previously seen ids.
            if isinstance(mask_id, torch.Tensor):
                cur_ids_list = mask_id.view(-1).tolist()
            else:  # fallback if loaded as list
                cur_ids_list = list(mask_id)

            prev_set = set(existing_ids_all)
            # print(prev_set)

            # IDs in current frame that have been seen before
            existing_cur_ids = [i for i in cur_ids_list if i in prev_set]
            # print(existing_cur_ids)
            # IDs that are new in this frame
            new_cur_ids = [i for i in cur_ids_list if i not in prev_set]

            # Torch tensor for later indexing logic (kept on CPU; moved later if needed)
            # existing_ids = torch.as_tensor(existing_cur_ids, dtype=masks.dtype)
            existing_ids = torch.tensor(existing_cur_ids, device=masks.device, dtype=torch.long)
            # print(existing_ids)

            # Append only the new ids to the global list
            if new_cur_ids:
                existing_ids_all.extend(new_cur_ids)
            
            # print(masks.shape, len(mask_id))
            
            maskidx = torch.where(masks)
            # print(masks.shape)
            # print(maskidx.shape)
            bi, yi, xi = maskidx
            # print(bi.shape, yi.shape, xi.shape)
            # Compute mask anchor
            voxel_vote = voxel_model.vox_center.clone()
            # print(rend_vote.device)
            # print(bi.device, yi.device, xi.device)
            # print(rend_vote.shape)
            # time_start = time.time()
            mask_anchor, mask_variance = compute_mask_anchor(maskidx, rend_vote)
            mask_anchor, mask_variance = reuse_mask_anchors(
                mask_anchor, mask_variance, mask_id, round_2_anchor_history
            )
            # print(mask_anchor.shape, mask_variance.shape)
            # input()
            # print("Till Anchor time: {:.4f}".format(time.time()-time_start_all))
            # Spread anchor value to pixels
            mu_view = torch.zeros([3, cam.image_height, cam.image_width], device="cuda")
            mu_view[:, yi, xi] = mask_anchor[bi].T  # Use average instead??
            mu_view_weight = torch.zeros([cam.image_height, cam.image_width], device="cuda")
            mu_view_weight[yi, xi] = 1     # Weighted by the rendered vote??
                                        # Weighted by variance??
            # mu_view_weight = mu_view_weight * cam.depth2normal(depth)[-1].squeeze(0) 
            dot = cam.depth2normal(depth,tol_cos=1, return_dot=True)[-1].squeeze(0)
            # print(dot.shape)
            mu_view_weight = mu_view_weight * dot.sum(0).norm()
            


            # Lift pixel values to voxels
            time_start = time.time()
            weight, weighted_vote = voxel_model.lift_image(
                mu_view, mu_view_weight, cam, debug=True
            )
            weight, weighted_vote = weight/(vox_center.size(0)), weighted_vote/(vox_center.size(0))
            # print(weight.min(), weight.max(), weight.mean(), weight.std())
            # input()

            vox_to_depth = feat_volume.get_point_to_depth_distance(cam, depth, tolerance=second_round_tolerance).unsqueeze(1)
            # print(vox_to_depth.min(), vox_to_depth.max(), vox_to_depth.mean(), vox_to_depth.median())
            # print(vox_to_depth.shape)
            # print(weight.shape, weighted_vote.shape)
            # input()
            weight = weight * (1.0 / (1e-6 + vox_to_depth))
            weighted_vote = weighted_vote * (1.0 / (1e-6 + vox_to_depth))

            row_keep = (vox_to_depth <= 10000).to(weight.dtype)
            weight = weight * row_keep
            weighted_vote = weighted_vote * row_keep.to(weighted_vote.dtype)



            # weight[weight < weight.mean()/10.0] *= 0
            # weighted_vote[(weight < weight.mean()/10.0).squeeze()] *= 0
            # print("Till Lift time: {:.4f}".format(time.time()-time_start_all))

            # time_start = time.time()
            feat_volume.first_round_fusion(cam, depth, weighted_vote, weight, mask_anchor, mask_variance, mask_id)
            # print("Till Fusion time: {:.4f}".format(time.time()-time_start_all))

            if save_img_round_2==True:
                # Save colored segmentation visualization for round 2 (similar to round 1)
                try:
                    H, W = masks.shape[-2], masks.shape[-1]
                    seg = torch.zeros((H, W), dtype=torch.long, device=masks.device)

                    # paint largest first so smaller masks can overwrite overlaps
                    areas = masks.flatten(1).sum(1)
                    order = torch.argsort(areas, descending=True)
                    for idx in order.tolist():
                        seg[masks[idx]] = mask_id[idx]

                    seg_cpu = seg.detach().to('cpu')
                    palette = colors.detach().to('cpu').float().clamp(0, 1)

                    render = torch.zeros((H, W, 3), dtype=palette.dtype)
                    uniq_ids = torch.unique(seg_cpu)
                    for uid in uniq_ids.tolist():
                        if uid <= 0:
                            continue
                        pid = uid if uid < palette.shape[0] else (uid % palette.shape[0])
                        render[seg_cpu == uid] = palette[pid]

                    vis_dir = os.path.join(example_dir, "round2_masks")
                    os.makedirs(vis_dir, exist_ok=True)

                    fig, ax = plt.subplots(nrows=1, ncols=2, figsize=(10, 4))
                    ax[0].imshow(im_tensor2np(cam.image))
                    ax[1].imshow(render.numpy())
                    ax[0].axis('off')
                    ax[1].axis('off')
                    plt.savefig(os.path.join(vis_dir, f"spam_mask_round2_{cnt}.png"))
                    plt.close(fig)
                except Exception as e:
                    print(f"[round2 save] Failed to save colored segmentation: {e}")
            cnt += 1
            torch.cuda.empty_cache()
            gc.collect()

    # # Cleanup: remove empty classes (except background 0)
    # to_remove = []
    # for cid, obj in feat_volume.groups.objects.items():
    #     if cid != 0 and obj['radius'] == 0 and torch.all(obj['center'] == 0):
    #         to_remove.append(cid)
    # for cid in to_remove:
    #     feat_volume.groups.objects.pop(cid, None)

    # Build a mapping for compact IDs:
    # keep background 0 as 0, remap non-zero IDs to 1,2,3,...
    non_zero_ids = sorted(cid for cid in feat_volume.groups.objects.keys() if cid != 0)
    id_map = {0: 0}
    for new_id, old_id in enumerate(non_zero_ids, start=1):
        id_map[old_id] = new_id

    # Remap the group objects to the new compact IDs
    new_objects = {}
    for old_id, obj in feat_volume.groups.objects.items():
        new_objects[id_map[old_id]] = obj
    feat_volume.groups.objects = new_objects
    
torch.cuda.empty_cache()
all_time_end = time.time()
print(f"Total grouping & lifting time: {all_time_end - all_time_start:.4f} seconds")
# input()

feature = feat_volume.feature.nan_to_num_()
weight = feat_volume.center_weight.nan_to_num_()
groups = feat_volume.groups
vox_size = feat_volume.vox_sizes
# vox_center = vox_center
# print(feature.max())
# save the current feature volume for later loading
save_dir = os.path.join(OUTPUT_ROOT, "feats")
os.makedirs(save_dir, exist_ok=True)
save_path = os.path.join(save_dir, "feature_volume_base.pt")

torch.save({
    "feat":       feat_volume.feature.detach().cpu(),
    "weight":     feat_volume.center_weight.detach().cpu(),
    "observed_views": feat_volume.observed_views.detach().cpu(),
    "groups":     feat_volume.groups
}, save_path)
print(f"Feature volume saved to {save_path}")
torch.cuda.empty_cache()
del feat_volume

# exit()

# print(groups.objects.keys())
# for obj_id, obj in groups.objects.items():
#     print(f"Object {obj_id} center: {obj['center']}")
# input()

# Initialize labels
# torch.manual_seed(9453)

# Best-effort GPU memory release before proceeding

if torch.cuda.is_available():
    torch.cuda.synchronize()

# Drop heavy SAM2 components
for _name in ['predictor', 'sam2_model', 'mask_generator', 'mask_generator_2']:
    if _name in globals():
        try:
            _obj = globals()[_name]
            try:
                # Move to CPU if possible before deleting
                if hasattr(_obj, 'to'):
                    _obj.to('cpu')
            except Exception:
                pass
        except Exception:
            pass
        try:
            del globals()[_name]
        except Exception:
            pass

# Move large tensors kept for the next stage to CPU to free VRAM now
for _name in ['feature', 'weight']:
    if _name in globals():
        _val = globals()[_name]
        if isinstance(_val, torch.Tensor) and _val.is_cuda:
            globals()[_name] = _val.detach().to('cpu', copy=True)

# Clean up transient tensors from the previous stage (ignore if not defined)
for _name in [
    'masks', 'mask_input', 'clean_masks', 'clean_masks_bin', 'prompt_points', 'prompt_labels',
    'boxes', 'ids', 'id_list', 'centers', 'render_pkg', 'depth', 'weighted_vote', 'vox_to_depth',
    'mu_view', 'mu_view_weight', 'mask_anchor', 'mask_variance', 'mask_anchor_original',
    'mask_variance_original', 'existing_ids', 'existing_ids_all', 'sam_auto_masks',
    'separated_masks', 'img_seg'
]:
    if _name in globals():
        try:
            del globals()[_name]
        except Exception:
            pass

# Final cleanup
_gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()
    torch.cuda.ipc_collect()
    torch.cuda.reset_peak_memory_stats()

object_ids = torch.tensor(list(groups.objects.keys())).cuda()
object_centers = torch.cat([obj['center'].unsqueeze(0) for obj in groups.objects.values()],0).float().cuda()[:]
object_vars = torch.tensor([obj['radius'] for obj in groups.objects.values()]).float().cuda()[:]
valid = weight.squeeze(1) > 0
voxel_vote_view_i = (feature / weight.clamp_min(1e-20)).float().cuda()

# labels = torch.argmin(torch.cdist(voxel_vote_view_i, mask_anchor), dim=1)
# labels[~valid] = -1

# The result if with variance may be unexpected
# Need to inspect if the variance is correct and if the probability model making sense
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
# if post_process==True:
#     vox_center_sorted = vox_center[vox_sort_idx]
#     N = vox_center_sorted.shape[0]
#     device = vox_center_sorted.device

#     # inverse index once
#     inv_vox_sort_idx = torch.empty_like(vox_sort_idx)
#     inv_vox_sort_idx[vox_sort_idx] = torch.arange(N, device=device)

#     # controls
#     n_passes     = int(os.environ.get("SMOOTH_PASSES", 3))
#     target_chunk = int(os.environ.get("SMOOTH_CHUNK", 200000))
#     early_stop   = bool(int(os.environ.get("SMOOTH_EARLY_STOP", 1)))
#     radius       = int(os.environ.get("SMOOTH_RADIUS", 5))

#     offsets = torch.arange(-radius, radius + 1, device=device)
#     win = offsets.numel()

#     prev = voxel_vote_view_i
#     with torch.no_grad():
#         for _ in range(n_passes):
#             voxel_vote_view_i_sorted = prev[vox_sort_idx]
#             C = voxel_vote_view_i_sorted.shape[1]
#             dtype = voxel_vote_view_i_sorted.dtype

#             # rows that have non-zero votes for this pass
#             row_is_nonzero = (voxel_vote_view_i_sorted.abs().sum(dim=1) > 0)  # (N,)
#             chunk_size = max(1, min(target_chunk, N))
#             smoothed_sorted = torch.empty((N, C), device=device, dtype=dtype)

#             for start in range(0, N, chunk_size):
#                 end = min(start + chunk_size, N)
#                 B = end - start

#                 center_idx = torch.arange(start, end, device=device).unsqueeze(1)  # (B,1)
#                 neigh_idx = (center_idx + offsets.view(1, -1)).clamp_(0, N - 1)   # (B,win)

#                 # neighbors
#                 neigh_pos = vox_center_sorted[neigh_idx]                           # (B,win,3)
#                 centers_pos = vox_center_sorted[start:end].unsqueeze(1)            # (B,1,3)
#                 neigh_feat = voxel_vote_view_i_sorted[neigh_idx]                   # (B,win,C)
#                 neigh_nonzero = row_is_nonzero[neigh_idx]                          # (B,win) bool

#                 # distances and median threshold
#                 dists = torch.norm(neigh_pos - centers_pos, dim=2)                 # (B,win)
#                 d_sorted, _ = torch.sort(dists, dim=1)
#                 thr = d_sorted[:, win // 2]                                        # (B,)

#                 # keep within median distance and non-zero votes
#                 keep = (dists <= thr.unsqueeze(1)) & neigh_nonzero                 # (B,win)
#                 keep_f = keep.to(dtype).unsqueeze(2)                               # (B,win,1)

#                 num = (neigh_feat * keep_f).sum(dim=1)                             # (B,C)
#                 den = keep_f.sum(dim=1).clamp_min(1.0)                             # (B,1)
#                 smoothed_sorted[start:end] = num / den

#             new = smoothed_sorted[inv_vox_sort_idx]
#             if early_stop and torch.allclose(new, prev, atol=1e-6, rtol=0.0):
#                 prev = new
#                 break
#             prev = new

#     voxel_vote_view_i = prev
    


labels = _chunked_argmin_squared_cdist(voxel_vote_view_i, object_centers)
# Distance from each voxel's vote position to its assigned nearest object center
nearest_centers = object_centers[labels]  # (N, 3)
distances = torch.norm(voxel_vote_view_i - nearest_centers, dim=1)
distances[~valid] = float('inf')
labels[~valid] = 0

# labels = torch.zeros((len(vox_center), 3), dtype=torch.float16, device='cuda')


# # Assign labels based on groups
# # time_start = time.time()
# # Extract centers of objects in groups.objects
# object_centers = torch.cat([obj['center'].unsqueeze(0) for obj in groups.objects.values()],0).float()

# # Calculate the new positions of voxels
# new_voxel_positions = vox_center - feature

# # Find the nearest object center for each new position
# # Compute distances in batches to avoid OOM
# num_vox = new_voxel_positions.size(0)
# num_centers = object_centers.size(0)
# max_elements = 10_000_000  # target max elements per cdist call
# batch_size = max(1, int(max_elements // num_centers))

# dist_chunks = []
# idx_chunks = []
# keys_tensor = torch.tensor(list(groups.objects.keys()), device=object_centers.device)
# for start in range(0, num_vox, batch_size):
#     end = min(start + batch_size, num_vox)
#     chunk_voxels = new_voxel_positions[start:end]
#     chunk_distances = torch.cdist(chunk_voxels, object_centers)
#     dist_min, idx = chunk_distances.min(dim=1)
#     dist_chunks.append(dist_min)
#     idx_chunks.append(keys_tensor[idx])

# distances  = torch.cat(dist_chunks, dim=0)
# ids = torch.cat(idx_chunks, dim=0)
# print(object_ids)
ids = object_ids[labels.long()]


# distances = torch.cat(dist_chunks, dim=0)
# nearest_object_indices = distances.argmin(dim=1)
# ids = torch.tensor(list(groups.objects.keys()), device='cuda')[nearest_object_indices]

# Assign id 0 to voxels whose smallest distance to object centers is larger than 10 * finest_voxel_size
if assignment_min_weight_ratio is None:
    min_weight = weight.mean() / (25 / (denoise_level + 1e-20))
else:
    min_weight = weight.mean() * float(assignment_min_weight_ratio)
if assignment_distance_voxels is None:
    max_assignment_distance = 2 * (25 / (denoise_level + 1e-20)) * vox_size
else:
    max_assignment_distance = float(assignment_distance_voxels) * vox_size
ids[(weight < min_weight).squeeze()] = 0
ids[distances > max_assignment_distance] = 0
mask_zero = (feature == 0).all(dim=1)
ids[mask_zero] = 0


# if post_process==True:
#     import faiss
#     import tqdm
#     print(f"Num GPUs: {faiss.get_num_gpus()}")
#     ids_nonzero = ids[ids != 0]
#     voxels_nonzero = vox_center[ids != 0]
#     data = voxels_nonzero.cpu().numpy().astype('float32', copy=False)  # Convert to numpy for faiss
#     res = faiss.StandardGpuResources()
#     # res.setTempMemory(4 * 1024 * 1024 * 1024)
#     cpu_index = faiss.IndexFlatL2(3)   # build the index
#     index = faiss.index_cpu_to_gpu(res, 0, cpu_index)
#     index.add(np.ascontiguousarray(data))   # add vectors to the index
#     print(index.ntotal)
#     k = 200                          # we want to see 200 nearest neighbors
#     batch_size = 10000
#     new_ids = torch.zeros_like(ids, dtype=torch.int64)
#     for i in tqdm.tqdm(range(0, len(vox_center), batch_size)):
#         voxels_batch = vox_center[i:i+batch_size]
#         batch = voxels_batch.cpu().numpy().astype('float32', copy=False)
#         batch = np.ascontiguousarray(batch)
#         _, I = index.search(batch, k)     # actual search
#         # perform k-NN majority vote for each voxel in the batch
#         idx_tensor = torch.from_numpy(I).long().to(ids_nonzero.device)    # (batch_size, k)
#         neighbor_labels = ids_nonzero[idx_tensor]                        # gather neighbor labels
#         mode_labels = neighbor_labels.mode(dim=1).values                 # compute majority vote
#         new_ids[i:i+batch_size] = mode_labels
#     ids = new_ids

    



# exit()

# # For voxels with id 0, assign a new label based on the majority vote of its 5 nearest neighbors (with nonzero labels)
# zero_mask = (ids == 0)
# if zero_mask.sum() > 0:
#     nonzero_mask = (ids != 0)
#     # Ensure voxel positions are on the same device as ids
#     pos = vox_center.to(ids.device)
#     pos_zero = pos[zero_mask]
#     pos_nonzero = pos[nonzero_mask]
#     ids_nonzero = ids[nonzero_mask]
#     if pos_nonzero.shape[0] > 0:
#         # Compute pairwise distances in chunks to reduce memory usage
#         chunk_size = 100
#         nearest_indices_list = []
#         print(pos_zero.shape)
#         for i in range(0, pos_zero.shape[0], chunk_size):
#             pos_zero_chunk = pos_zero[i:i+chunk_size]
#             dists_chunk = torch.cdist(pos_zero_chunk, pos_nonzero)
#             nearest_indices_chunk = dists_chunk.topk(5, dim=1, largest=False).indices
#             nearest_indices_list.append(nearest_indices_chunk)
#         nearest_indices = torch.cat(nearest_indices_list, dim=0)
#         neighbor_labels = ids_nonzero[nearest_indices]
#         # Use mode to determine the majority label for each zero voxel
#         majority_labels = neighbor_labels.mode(dim=1).values
#         ids[zero_mask] = majority_labels

# Assign the corresponding color by colors[int(obj_id)]
labels = colors[ids.long()]
# print(labels.shape)
# input()

# for obj_id, obj in groups.objects.items():
#     center = torch.tensor(obj['center'], device='cuda')
#     radius = obj['radius']
#     distances = torch.norm((vox_center - feature) - center, dim=1)
#     inside_sphere = (distances <= (radius*1.0)).float()
#     labels[inside_sphere.nonzero(), :] = colors[int(obj_id)].cuda()
# time_end = time.time()
# print(f"Time: {time_end - time_start}")
# exit()


# assign a new tensor where index of geo_grid_ori >= 0 set to 100 and geo_grid_ori < 0 set to -100
# voxel_model._geo_grid_pts.data[:] = torch.where(geo_grid_ori >= 0, torch.tensor(100.0, device=geo_grid_ori.device), torch.tensor(-100.0, device=geo_grid_ori.device))
# voxel_model._geo_grid_pts.data[:] = torch.ones_like(voxel_model._geo_grid_pts)
with torch.no_grad():
    for cam in tr_cams[::len(tr_cams)//5]:
        # # use vox projection
        # render_pkg = voxel_model.render(cam, output_depth=True, output_T=True)
        # depth = render_pkg['depth'][0] / (1 - render_pkg['T'][0]).clamp_min(1e-6)
        # render_clscolor = feat_volume.project(cam=cam, depth=depth,feats=labels).float().cpu().numpy()
        

        voxel_model.sh0.data[:] = rgb2shzero(labels[invmap])
        
        voxel_model.shs.data[:] = 0
        render_pkg = voxel_model.render(cam, color_mode='dontcare', output_depth=True, output_T=True)
        seg_vox_id = render_pkg['hit_vox_id']
        if seg_vox_id.shape != (cam.image_height, cam.image_width):
            seg_vox_id = F.interpolate(
                seg_vox_id[None, None].float(),
                size=(cam.image_height, cam.image_width),
                mode='nearest',
            )[0, 0].to(render_pkg['hit_vox_id'].dtype)
        seg_vox_id = seg_vox_id.cpu()
        # print(seg_vox_id.shape)
        # print(render_pkg['depth'].shape)
        # input()
        seg_id_np = seg_vox_id.cpu()
        HW = seg_id_np.shape        # shape H×W, each entry is a voxel‐id
        # get the color palette as an H×W×3 uint8 array
        palette = (labels[invmap].cpu())   # shape N×3, float in [0,1] → uint8 in [0,255]
        seg_rgb = palette[seg_id_np.view(-1)].view(HW[0], HW[1],3)  # shape H×W×3, each entry is a color
        seg_rgb[seg_id_np == -1] = 0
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
        save_dir = os.path.join(OUTPUT_ROOT, 'hough_voting_single_view')
        os.makedirs(save_dir, exist_ok=True)
        plt.savefig(os.path.join(save_dir, cam.image_name+".png"))

# exit()

# if post_process==True:
#     time_start_all = time.time()

#     # Sort once (octree / spatial order) to make 1D smoothing meaningful
#     inv_vox_sort_idx = torch.zeros_like(vox_sort_idx)
#     inv_vox_sort_idx[vox_sort_idx] = torch.arange(len(vox_sort_idx), device=vox_sort_idx.device)
#     ids_sorted = ids[vox_sort_idx]
#     vox_center_sorted = vox_center[vox_sort_idx]

#     # Hyper params (env overridable)
#     window_radius = int(os.environ.get("MAJORITY_FILTER_RADIUS", 5))
#     exclude_bg   = bool(int(os.environ.get("MAJORITY_EXCLUDE_BG", 1)))
#     target_mb    = int(os.environ.get("MAJORITY_CHUNK_TARGET_MB", 20000))
#     n_passes     = int(os.environ.get("MAJORITY_FILTER_PASSES", 5))
#     # Optional radius schedule: multiply radius each pass (e.g. 1.0 = fixed)
#     radius_scale = float(os.environ.get("MAJORITY_RADIUS_SCALE", 1.0))
#     # Early stop if no change
#     enable_early_stop = bool(int(os.environ.get("MAJORITY_EARLY_STOP", 1)))

#     if ids_sorted.dim() != 1:
#         ids_sorted = ids_sorted.view(-1)

#     def majority_pass(ids_vec: torch.Tensor, radius: int, vox_center: torch.Tensor) -> torch.Tensor:
#         if radius <= 0 or ids_vec.numel() == 0:
#             return ids_vec
#         device = ids_vec.device
#         dtype  = ids_vec.dtype
#         sentinel = -1
#         win = 2 * radius + 1
#         N = ids_vec.numel()

#         pad_left = torch.full((radius,), sentinel, dtype=dtype, device=device)
#         pad_right = torch.full((radius,), sentinel, dtype=dtype, device=device)
#         padded = torch.cat([pad_left, ids_vec, pad_right], dim=0)

#         # memory budget per chunk
#         bytes_per_elem = torch.tensor([], dtype=dtype).element_size()
#         max_elems = (target_mb * 1024 * 1024) // max(1, bytes_per_elem)
#         chunk_size = max(1, int(max_elems // max(win,1)))
#         chunk_size = min(chunk_size, 200_000)  # safety upper bound

#         out = torch.empty_like(ids_vec)

#         for start in range(0, N, chunk_size):
#             end = min(start + chunk_size, N)
#             slice_padded = padded[start : end + win - 1]          # length (end-start)+win-1
#             windows = slice_padded.unfold(0, win, 1)              # (B, win)
#             # print(windows.shape)
#             # input()
#             if exclude_bg:
#                 windows = torch.where(windows == 0,
#                                        torch.full_like(windows, sentinel),
#                                        windows)
#             # Distance-based pruning inside window:
#             # Remove neighbors whose 3D distance from the center voxel exceeds
#             # the median of valid neighbor distances (per center).
#             B = windows.size(0)
#             if radius > 0 and B > 0:
#                 N_total = vox_center.size(0)

#                 # Global indices of centers in this chunk
#                 center_idx = torch.arange(start, end, device=device)  # (B,)

#                 # Offsets for each position in the window
#                 offsets = torch.arange(-radius, radius + 1, device=device)  # (win,)

#                 # Neighbor indices for each center (B, win)
#                 neigh_idx = center_idx.unsqueeze(1) + offsets.unsqueeze(0)

#                 # Valid neighbor mask (inside bounds)
#                 neigh_valid = (neigh_idx >= 0) & (neigh_idx < N_total)

#                 if neigh_valid.any():
#                     # Clamp for safe indexing, then gather neighbor positions
#                     neigh_idx_clamped = neigh_idx.clamp(0, N_total - 1)
#                     center_pos = vox_center[center_idx]                       # (B,3)
#                     neigh_pos = vox_center[neigh_idx_clamped]                 # (B,win,3)

#                     # Distances (B, win)
#                     dists = torch.norm(neigh_pos - center_pos.unsqueeze(1), dim=2)

#                     # Mask out invalid neighbors with +inf so they go to the end after sort
#                     dists_masked = dists.clone()
#                     dists_masked[~neigh_valid] = float('inf')

#                     # Sort to get per-row median over valid neighbors
#                     dists_sorted, _ = torch.sort(dists_masked, dim=1)

#                     # Number of valid neighbors per row
#                     num_valid = neigh_valid.sum(dim=1)  # (B,)

#                     # Median index (integer) for each row; clamp to handle rows with 0 valid
#                     median_idx = torch.clamp((num_valid - 1) // 2, min=0)

#                     # Gather median distance (if no valid neighbors -> inf -> keeps none except center)
#                     median_vals = dists_sorted[torch.arange(B, device=device), median_idx]

#                     # Keep neighbors whose distance <= median (and are valid)
#                     keep_mask = (dists <= median_vals.unsqueeze(1)) & neigh_valid

#                     # Always keep the exact center position (offset == 0)
#                     center_col = radius  # offset 0 position
#                     keep_mask[:, center_col] = keep_mask[:, center_col] | neigh_valid[:, center_col]

#                     # Exclude (set to sentinel) the neighbors that are valid but not kept
#                     drop_mask = neigh_valid & (~keep_mask)
#                     if drop_mask.any():
#                         windows[drop_mask] = sentinel

#             sorted_w, _ = torch.sort(windows, dim=1)
#             valid = sorted_w >= 0
#             B = sorted_w.size(0)

#             is_new = torch.zeros_like(sorted_w, dtype=torch.bool)
#             if win > 0:
#                 is_new[:, 0] = valid[:, 0]
#                 if win > 1:
#                     diff = sorted_w[:, 1:] != sorted_w[:, :-1]
#                     is_new[:, 1:] = diff & valid[:, 1:]

#             group_id = torch.where(is_new,
#                                    torch.ones_like(sorted_w, dtype=torch.int32),
#                                    torch.zeros_like(sorted_w, dtype=torch.int32))
#             group_id = torch.cumsum(group_id, dim=1) - 1
#             group_id = torch.where(valid, group_id, torch.full_like(group_id, -1))

#             if valid.any():
#                 max_groups = win
#                 counts = torch.zeros((B, max_groups), dtype=torch.int32, device=device)
#                 valid_pos = group_id >= 0
#                 if valid_pos.any():
#                     rows_idx = torch.nonzero(valid_pos, as_tuple=False)[:, 0]
#                     grp_idx = group_id[valid_pos]
#                     counts.index_put_((rows_idx, grp_idx),
#                                       torch.ones_like(grp_idx, dtype=torch.int32),
#                                       accumulate=True)

#                 group_values = torch.full((B, max_groups), sentinel, dtype=dtype, device=device)
#                 first_occ = is_new & valid
#                 if first_occ.any():
#                     fr = torch.nonzero(first_occ, as_tuple=False)
#                     fr_rows = fr[:, 0]
#                     fr_cols = fr[:, 1]
#                     fr_gid = group_id[fr_rows, fr_cols]
#                     group_values[fr_rows, fr_gid] = sorted_w[fr_rows, fr_cols]

#                 _, max_grp = counts.max(dim=1)
#                 chosen = group_values[torch.arange(B, device=device), max_grp]
#                 no_valid = ~valid.any(dim=1)
#                 chosen[no_valid] = 0
#                 chosen = torch.where(chosen == sentinel,
#                                      torch.zeros_like(chosen),
#                                      chosen)
#             else:
#                 chosen = torch.zeros(end - start, dtype=dtype, device=device)

#             out[start:end] = chosen.to(dtype)
#         return out

#     prev_ids = ids_sorted
#     current_radius = window_radius
#     for p in range(n_passes):
#         t0 = time.time()
#         new_ids = majority_pass(prev_ids, int(round(current_radius)), vox_center_sorted)
#         changed = (new_ids != prev_ids).any().item()
#         prev_ids = new_ids
#         dt = time.time() - t0
#         print(f"Majority pass {p+1}/{n_passes} radius={int(round(current_radius))} "
#               f"time={dt:.3f}s changed={changed}")
#         current_radius *= radius_scale
#         if enable_early_stop and not changed:
#             print("Early stop: no changes in this pass.")
#             break

#     ids_smoothed = prev_ids
#     # Undo sorting
#     ids = ids_smoothed[inv_vox_sort_idx]

#     total_dt = time.time() - time_start_all
#     print(f"Completed {n_passes} smoothing passes (or early stopped) in {total_dt:.3f}s")




if post_process==True:
    time_start_all = time.time()

    # Sort once (octree / spatial order) to make 1D smoothing meaningful
    inv_vox_sort_idx = torch.zeros_like(vox_sort_idx)
    inv_vox_sort_idx[vox_sort_idx] = torch.arange(len(vox_sort_idx), device=vox_sort_idx.device)
    ids_sorted = ids[vox_sort_idx]
    vox_center_sorted = vox_center[vox_sort_idx]

    # Hyper params (env overridable)
    window_radius = post_process_window
    exclude_bg   = bool(int(os.environ.get("MAJORITY_EXCLUDE_BG", 1)))
    target_mb    = int(os.environ.get("MAJORITY_CHUNK_TARGET_MB", 1000))
    n_passes     = post_process_round
    # Optional radius schedule: multiply radius each pass (e.g. 1.0 = fixed)
    radius_scale = float(os.environ.get("MAJORITY_RADIUS_SCALE", 1.0))
    k_in_window = post_process_neighbor
    # Early stop if no change
    enable_early_stop = bool(int(os.environ.get("MAJORITY_EARLY_STOP", 1)))

    if ids_sorted.dim() != 1:
        ids_sorted = ids_sorted.view(-1)

    def majority_pass(ids_vec: torch.Tensor, radius: int, vox_center: torch.Tensor) -> torch.Tensor:
        if radius <= 0 or ids_vec.numel() == 0:
            return ids_vec
        device = ids_vec.device
        dtype  = ids_vec.dtype
        sentinel = -1
        win = 2 * radius + 1
        N = ids_vec.numel()

       

        pad_left = torch.full((radius,), sentinel, dtype=dtype, device=device)
        pad_right = torch.full((radius,), sentinel, dtype=dtype, device=device)
        padded = torch.cat([pad_left, ids_vec, pad_right], dim=0)

        # memory budget per chunk
        bytes_per_elem = torch.tensor([], dtype=dtype).element_size()
        max_elems = (target_mb * 1024 * 1024) // max(1, bytes_per_elem)
        chunk_size = max(1, int(max_elems // max(win,1)))
        chunk_size = min(chunk_size, 200_000)  # safety upper bound

        out = torch.empty_like(ids_vec)

        for start in range(0, N, chunk_size):
            end = min(start + chunk_size, N)
            slice_padded = padded[start : end + win - 1]          # length (end-start)+win-1
            windows = slice_padded.unfold(0, win, 1)              # (B, win)

            if exclude_bg:
                windows = torch.where(windows == 0,
                                       torch.full_like(windows, sentinel),
                                       windows)

            # K-nearest-neighbors in 3D within the 1D window
            B = windows.size(0)
            if radius > 0 and B > 0:
                N_total = vox_center.size(0)

                # Global indices of centers in this chunk
                center_idx = torch.arange(start, end, device=device)  # (B,)

                # Offsets for each position in the window
                offsets = torch.arange(-radius, radius + 1, device=device)  # (win,)

                # Neighbor indices for each center (B, win)
                neigh_idx = center_idx.unsqueeze(1) + offsets.unsqueeze(0)

                # Valid neighbor mask (inside bounds)
                neigh_valid = (neigh_idx >= 0) & (neigh_idx < N_total)

                if neigh_valid.any():
                    # Clamp for safe indexing, then gather neighbor positions
                    neigh_idx_clamped = neigh_idx.clamp(0, N_total - 1)
                    center_pos = vox_center[center_idx]                       # (B,3)
                    neigh_pos = vox_center[neigh_idx_clamped]                 # (B,win,3)

                    # Distances (B, win)
                    dists = torch.norm(neigh_pos - center_pos.unsqueeze(1), dim=2)

                    # Set invalid neighbors to +inf so they won't be selected
                    dists_masked = dists.clone()
                    dists_masked[~neigh_valid] = float('inf')

                    # Always keep the exact center position (offset == 0 -> col 'radius')
                    center_col = radius
                    dists_masked[:, center_col] = -1e9

                    # Select k nearest (smallest distances)
                    k_sel = min(k_in_window, win)
                    topk_idx = torch.topk(dists_masked, k=k_sel, dim=1, largest=False).indices  # (B,k)

                    keep_mask = torch.zeros_like(neigh_valid, dtype=torch.bool)  # (B,win)
                    rows = torch.arange(B, device=device).unsqueeze(1).expand_as(topk_idx)
                    keep_mask[rows, topk_idx] = True
                    # Ensure we don't keep invalid positions
                    keep_mask &= neigh_valid

                    # Drop the rest (set to sentinel)
                    drop_mask = neigh_valid & (~keep_mask)
                    if drop_mask.any():
                        windows[drop_mask] = sentinel

            # Majority vote among kept neighbors
            sorted_w, _ = torch.sort(windows, dim=1)
            valid = sorted_w >= 0
            B = sorted_w.size(0)

            is_new = torch.zeros_like(sorted_w, dtype=torch.bool)
            if win > 0:
                is_new[:, 0] = valid[:, 0]
                if win > 1:
                    diff = sorted_w[:, 1:] != sorted_w[:, :-1]
                    is_new[:, 1:] = diff & valid[:, 1:]

            group_id = torch.where(is_new,
                                   torch.ones_like(sorted_w, dtype=torch.int32),
                                   torch.zeros_like(sorted_w, dtype=torch.int32))
            group_id = torch.cumsum(group_id, dim=1) - 1
            group_id = torch.where(valid, group_id, torch.full_like(group_id, -1))

            if valid.any():
                max_groups = win
                counts = torch.zeros((B, max_groups), dtype=torch.int32, device=device)
                valid_pos = group_id >= 0
                if valid_pos.any():
                    rows_idx = torch.nonzero(valid_pos, as_tuple=False)[:, 0]
                    grp_idx = group_id[valid_pos]
                    counts.index_put_((rows_idx, grp_idx),
                                      torch.ones_like(grp_idx, dtype=torch.int32),
                                      accumulate=True)

                group_values = torch.full((B, max_groups), sentinel, dtype=dtype, device=device)
                first_occ = is_new & valid
                if first_occ.any():
                    fr = torch.nonzero(first_occ, as_tuple=False)
                    fr_rows = fr[:, 0]
                    fr_cols = fr[:, 1]
                    fr_gid = group_id[fr_rows, fr_cols]
                    group_values[fr_rows, fr_gid] = sorted_w[fr_rows, fr_cols]

                _, max_grp = counts.max(dim=1)
                chosen = group_values[torch.arange(B, device=device), max_grp]
                no_valid = ~valid.any(dim=1)
                chosen[no_valid] = 0
                chosen = torch.where(chosen == sentinel,
                                     torch.zeros_like(chosen),
                                     chosen)
            else:
                chosen = torch.zeros(end - start, dtype=dtype, device=device)

            out[start:end] = chosen.to(dtype)
        return out

    prev_ids = ids_sorted
    current_radius = window_radius
    for p in range(n_passes):
        t0 = time.time()
        new_ids = majority_pass(prev_ids, int(round(current_radius)), vox_center_sorted)
        changed = (new_ids != prev_ids).any().item()
        prev_ids = new_ids
        dt = time.time() - t0
        print(f"Majority (kNN-in-window) pass {p+1}/{n_passes} radius={int(round(current_radius))} "
              f"time={dt:.3f}s changed={changed}")
        current_radius *= radius_scale
        if enable_early_stop and not changed:
            print("Early stop: no changes in this pass.")
            break

    ids_smoothed = prev_ids
    # Undo sorting
    ids = ids_smoothed[inv_vox_sort_idx]

    total_dt = time.time() - time_start_all
    print(f"Completed {n_passes} kNN-in-window smoothing passes (or early stopped) in {total_dt:.3f}s")

# if post_process == True:
#     t0 = time.time()

#     # Adjustable knobs via env
#     K = int(os.environ.get("KNN_K", "100"))                     # neighbors
#     TARGET_ELEMS = int(os.environ.get("KNN_TARGET_ELEMS", "20000000"))  # max elements per dist block (C * D)
#     Q_CHUNK = int(os.environ.get("KNN_Q_CHUNK", "16384"))       # query rows per chunk
#     DB_BLOCK_HINT = int(os.environ.get("KNN_DB_BLOCK", "131072"))  # db columns per block
#     USE_FP16 = int(os.environ.get("KNN_FP16", "0")) != 0        # compute matmul in fp16

#     positions = vox_center.to(ids.device)  # (N,3)
#     nonzero_mask = ids != 0
#     pos_nz = positions[nonzero_mask]       # (M,3)
#     ids_nz = ids[nonzero_mask]             # (M,)

#     if pos_nz.numel() > 0:
#         ids_denoised = ids.clone()
#         M = pos_nz.shape[0]
#         k_small = int(min(K, M))

#         x = pos_nz  # (M,3)
#         x2 = (x.float() ** 2).sum(1)  # (M,)

#         with torch.no_grad():
#             for s in range(0, positions.shape[0], Q_CHUNK):
#                 e = min(s + Q_CHUNK, positions.shape[0])
#                 q = positions[s:e]  # (C,3)
#                 q2 = (q.float() ** 2).sum(1, keepdim=True)  # (C,1)

#                 C = e - s
#                 # ensure C * D <= TARGET_ELEMS
#                 db_block = min(DB_BLOCK_HINT, max(1, TARGET_ELEMS // max(C, 1)))

#                 best_d2 = torch.full((C, k_small), float('inf'), device=ids.device)
#                 best_idx = torch.full((C, k_small), -1, dtype=torch.long, device=ids.device)

#                 for t in range(0, M, db_block):
#                     u = min(t + db_block, M)
#                     x_block = x[t:u]                    # (D,3)
#                     x2_block = x2[t:u]                  # (D,)

#                     if USE_FP16:
#                         # matmul in fp16, accumulate to fp32
#                         d2_block = (
#                             q2 + x2_block.unsqueeze(0)
#                             - 2.0 * (q.half() @ x_block.half().t()).float()
#                         )
#                     else:
#                         d2_block = q2 + x2_block.unsqueeze(0) - 2.0 * (q @ x_block.t())

#                     # Merge candidates with current best
#                     cand_d2 = torch.cat([best_d2, d2_block], dim=1)  # (C, k + D)
#                     idx_block = torch.arange(t, u, device=ids.device).unsqueeze(0).expand(C, u - t)
#                     cand_idx = torch.cat([best_idx, idx_block], dim=1)  # (C, k + D)

#                     best_d2, sel = cand_d2.topk(k_small, dim=1, largest=False)
#                     best_idx = torch.gather(cand_idx, 1, sel)

#                 neigh_labels = ids_nz[best_idx]             # (C,k)
#                 mode_labels = neigh_labels.mode(dim=1).values
#                 ids_denoised[s:e] = mode_labels

#         ids = ids_denoised
#         print(f"Time for k-NN denoising: {time.time() - t0:.3f}s (K={K})")



ids_path = os.path.join(OUTPUT_ROOT, "voxel_ids.pt")
torch.save(ids.cpu(), ids_path)
print(f"Saved voxel ids to {ids_path}")

if bool(params.get("stop_after_grouping", False)):
    print("Stopping after grouping as requested by the tuning config.")
    raise SystemExit(0)


labels = colors[ids.long()]


voxel_model.shs.data[:] = 0
# geo_grid_ori = voxel_model._geo_grid_pts.data.clone()
# voxel_model._geo_grid_pts.data[:] = torch.ones_like(voxel_model._geo_grid_pts)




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

# interp_cams = tr_cams

outroot = '{}_demos_sam_label_hough_voting_single_view'.format(dataset_name)
scene_name = os.path.split(voxel_model.model_path)[1]
os.makedirs(outroot, exist_ok=True)

with torch.no_grad():

    voxel_model.sh0.data[:] = ori_sh0
    voxel_model.shs.data[:] = ori_shs
    voxel_model._geo_grid_pts.data[:] = geo_grid_ori
    video = [
        im_tensor2np(voxel_model.render(cam)['color'])
        for cam in tqdm(interp_cams)
    ]
    imageio.mimwrite(f"{outroot}/{scene_name}_rgb.mp4", video, quality=8, fps=30)

    # voxel_model.sh0.data[:] = rgb2shzero(viz_color)
    voxel_model.shs.data[:] = 0
    # voxel_model._geo_grid_pts.data[:] = torch.ones_like(voxel_model._geo_grid_pts)
    # voxel_model._geo_grid_pts.data[:] = torch.where(geo_grid_ori >= 0, torch.tensor(100.0, device=geo_grid_ori.device), torch.tensor(-100.0, device=geo_grid_ori.device))

    video = []
    for cam in tqdm(interp_cams):
        voxel_model.sh0.data[:] = rgb2shzero(labels[invmap])
        
        voxel_model.shs.data[:] = 0
        seg_vox_id = voxel_model.render(cam, color_mode='dontcare', output_depth=True, ss=1)['hit_vox_id'].cpu()
        seg_id_np = seg_vox_id.cpu()

        HW = seg_id_np.shape       
        palette = (labels[invmap].cpu())  
        seg_rgb = palette[seg_id_np.view(-1)].view(HW[0], HW[1],3)
        # set voxels with id -1 to black
        mask = (seg_id_np == -1)
        seg_rgb[mask] *= 0.0

        import scipy.ndimage as ndi
        # # convert to H×W×3 numpy array so np.all uses numpy, not torch
        seg_rgb_np = seg_rgb.cpu().numpy()
        # # find pixels where the color is exactly black
        mask_zero = np.all(seg_rgb_np == 0, axis=2)
        # seg_rgb_np[mask_zero] = voxel_model.render(cam)['color'].cpu().permute(1, 2, 0).numpy()[mask_zero]
        # # print(mask_zero)
        # # input()
        # if mask_zero.sum() > 0:
        #     # distance_transform_edt returns for each zero‐pixel the nearest nonzero coord
        #     _, (inds_y, inds_x) = ndi.distance_transform_edt(mask_zero,
        #                                                      return_indices=True)
        #     # assign each black pixel the color of its nearest non‐black neighbor
        #     seg_rgb_np[mask_zero] = seg_rgb_np[inds_y[mask_zero], inds_x[mask_zero]]
        # # convert back to torch Tensor in C×H×W layout
        seg_rgb = torch.from_numpy(seg_rgb_np).permute(2, 0, 1).to(device)

        render_clscolor = im_tensor2np(seg_rgb)

        # render_clscolor = im_tensor2np(voxel_model.render(cam)['color'].cpu())
        # save_dir = os.path.join(outroot, 'grouping_seg')
        # os.makedirs(save_dir, exist_ok=True)
        # file_path = os.path.join(save_dir, f"{cam.image_name}.png")
        # imageio.imwrite(file_path, render_clscolor)
        video.append(render_clscolor)
    for cam in tqdm(tr_cams):
        voxel_model.sh0.data[:] = rgb2shzero(labels[invmap])
        
        voxel_model.shs.data[:] = 0
        seg_vox_id = voxel_model.render(cam, color_mode='dontcare', output_depth=True, ss=1)['hit_vox_id'].cpu()
        seg_id_np = seg_vox_id.cpu()

        HW = seg_id_np.shape       
        palette = (labels[invmap].cpu())  
        seg_rgb = palette[seg_id_np.view(-1)].view(HW[0], HW[1],3)
        # set voxels with id -1 to black
        mask = (seg_id_np == -1)
        seg_rgb[mask] *= 0.0

        import scipy.ndimage as ndi
        # # convert to H×W×3 numpy array so np.all uses numpy, not torch
        seg_rgb_np = seg_rgb.cpu().numpy()
        # # find pixels where the color is exactly black
        mask_zero = np.all(seg_rgb_np == 0, axis=2)
        # seg_rgb_np[mask_zero] = voxel_model.render(cam)['color'].cpu().permute(1, 2, 0).numpy()[mask_zero]
        # # print(mask_zero)
        # # input()
        # if mask_zero.sum() > 0:
        #     # distance_transform_edt returns for each zero‐pixel the nearest nonzero coord
        #     _, (inds_y, inds_x) = ndi.distance_transform_edt(mask_zero,
        #                                                      return_indices=True)
        #     # assign each black pixel the color of its nearest non‐black neighbor
        #     seg_rgb_np[mask_zero] = seg_rgb_np[inds_y[mask_zero], inds_x[mask_zero]]
        # # convert back to torch Tensor in C×H×W layout
        seg_rgb = torch.from_numpy(seg_rgb_np).permute(2, 0, 1).to(device)

        render_clscolor = im_tensor2np(seg_rgb)

        # render_clscolor = im_tensor2np(voxel_model.render(cam)['color'].cpu())
        save_dir = os.path.join(outroot, 'grouping_seg')
        os.makedirs(save_dir, exist_ok=True)
        file_path = os.path.join(save_dir, f"{cam.image_name}.png")
        imageio.imwrite(file_path, render_clscolor)
        # video.append(render_clscolor)
        

    imageio.mimwrite(f"{outroot}/{scene_name}_A.mp4", video, quality=8, fps=30)

    voxel_model.sh0.data[:] = ori_sh0
    voxel_model.shs.data[:] = ori_shs
    video = []
    for cam in tqdm(interp_cams):

        seg_path = os.path.join(cfg.data['source_path'], "sam2",cam.image_name+".png")
        # print(seg_path)
        segmentation_mask = cv2.imread(seg_path, cv2.IMREAD_GRAYSCALE)
        # print(segmentation_mask)
        render_clscolor = torch.zeros((height, width, 3)).half()
        for i in range(256):
            render_clscolor[segmentation_mask == i] = colors[i].cpu()
        video.append(render_clscolor.numpy())
    imageio.mimwrite(f"{outroot}/{scene_name}_B.mp4", video, quality=8, fps=30)

# Composite all videos
v0 = cv2.VideoCapture(f"{outroot}/{scene_name}_rgb.mp4")
v1 = cv2.VideoCapture(f"{outroot}/{scene_name}_A.mp4")
v2 = cv2.VideoCapture(f"{outroot}/{scene_name}_B.mp4")
video = []
for i in trange(n_frames-1):
    ret, f0 = v0.read()
    ret, f1 = v1.read()
    ret, f2 = v2.read()
    # print(f0.shape, f1.shape, f2.shape)
    im = np.concatenate([f0, f1, f2], axis=1)[..., ::-1]
    video.append(im)

imageio.mimwrite(f"{outroot}/{scene_name}.mp4", video, fps=30)
Video(f"{outroot}/{scene_name}.mp4", width=1024)
