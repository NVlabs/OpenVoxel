# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

import os
import sys
import cv2
import tqdm
import torch
import numpy as np
import imageio.v2 as iio
from PIL import Image


def depth_path(depth_root, cam):
    return os.path.join(depth_root, f"{cam.image_name}.png")

def codebook_path(depth_root, cam):
    return os.path.join(depth_root, f"{cam.image_name}.npy")

def gather_todo_list(depth_root, cameras, force_rerun=False):
    # Gather list of camera to estimate depth
    todo_indices = []
    for i, cam in enumerate(cameras):
        if not os.path.exists(depth_path(depth_root, cam)) or force_rerun:
            todo_indices.append(i)
    return todo_indices

def load_depth_to_camera(depth_root, cameras, depth_name):
    for cam in tqdm.tqdm(cameras):
        depth_np = iio.imread(depth_path(depth_root, cam))
        codebook = np.load(codebook_path(depth_root, cam))
        setattr(cam, depth_name, torch.tensor(codebook[depth_np]))

def save_quantize_depth(depth_root, cam, depth):
    # Quantize depth map to 16 bit
    codebook = depth.quantile(torch.linspace(0, 1, 65536).cuda(), interpolation='nearest')
    depth_idx = torch.searchsorted(codebook, depth, side='right').clamp_max_(65535)
    depth_idx[(depth - codebook[depth_idx-1]).abs() < (depth - codebook[depth_idx]).abs()] -= 1
    assert depth_idx.max() <= 65535
    assert depth_idx.min() >= 0

    # Save result
    depth_np = depth_idx.cpu().numpy().astype(np.uint16)
    iio.imwrite(depth_path(depth_root, cam), depth_np)
    np.save(codebook_path(depth_root, cam), codebook.cpu().numpy().astype(np.float32))

def resize_maxres_divisible(im, len, divisible):
    max_res = max(im.shape[-2:])
    target_size = (
        divisible * round(len * im.shape[-2] / max_res / divisible),
        divisible * round(len * im.shape[-1] / max_res / divisible))
    im = torch.nn.functional.interpolate(im, size=target_size, mode='bilinear', antialias=True)
    return im


@torch.no_grad()
def prepare_depthanythingv2(cameras, source_path, force_rerun=False):

    depth_root = os.path.join(source_path, "mono_priors", "depthanythingv2")
    os.makedirs(depth_root, exist_ok=True)

    todo_indices = gather_todo_list(depth_root, cameras, force_rerun=force_rerun)
    
    if len(todo_indices):
        print(f"Infer depth for {len(todo_indices)} images. Saved to {depth_root}.")

        # Load model
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        depth_anything_v2_model = "depth-anything/Depth-Anything-V2-Large-hf"
        depth_anything_v2_revision = "7581137eff8d4e94f6e796d3baea0e9fa79b22d2"
        image_processor = AutoImageProcessor.from_pretrained(
            depth_anything_v2_model, revision=depth_anything_v2_revision)
        model = AutoModelForDepthEstimation.from_pretrained(
            depth_anything_v2_model, revision=depth_anything_v2_revision).cuda()

    for i in tqdm.tqdm(todo_indices):
        cam = cameras[i]

        # Inference depth
        inputs = image_processor(images=cam.image, return_tensors="pt", do_rescale=False)
        inputs['pixel_values'] = inputs['pixel_values'].cuda()
        outputs = model(**inputs)
        depth = outputs['predicted_depth'].squeeze()

        # Save result
        save_quantize_depth(depth_root, cam, depth)

    # Load the estimated depth
    print("Load the estimated depths to cameras.")
    load_depth_to_camera(depth_root, cameras, 'depthanythingv2')


def _camera_image_numpy(cam):
    image = cam.image.detach().cpu().float()
    if image.ndim == 3 and image.shape[0] in (1, 3, 4):
        image = image.permute(1, 2, 0)
    image = image[..., :3].clamp(0, 1)
    return (image.numpy() * 255.0).round().astype(np.uint8)


def _camera_matrices_numpy(cam):
    extrinsic = cam.w2c.detach().cpu().numpy().astype(np.float32)
    intrinsic = np.array([
        [cam.image_width / (2 * cam.tanfovx), 0, cam.cx],
        [0, cam.image_height / (2 * cam.tanfovy), cam.cy],
        [0, 0, 1],
    ], dtype=np.float32)
    return extrinsic, intrinsic


@torch.no_grad()
def prepare_depthanythingv3(
        cameras, source_path, repo_path="", model_path="",
        model_id="depth-anything/DA3-BASE",
        model_revision="f4a6c9b3c95e41c82048423d3493a81ec3fa810e",
        process_res=504, chunk_size=16, force_rerun=False):
    """Cache pose-conditioned DA3 depth without changing camera/test inputs.

    Only training images and their reconstruction cameras are passed to DA3.
    Chunks cap memory use; if one item in a chunk is absent, the complete chunk
    is regenerated to preserve its multi-view context.
    """
    model_tag = model_id.rsplit("/", 1)[-1].lower().replace("_", "-")
    depth_root = os.path.join(
        source_path, "mono_priors", f"depthanythingv3_{model_tag}")
    os.makedirs(depth_root, exist_ok=True)

    todo_indices = set(gather_todo_list(
        depth_root, cameras, force_rerun=force_rerun))
    if todo_indices:
        # Reject missing/incomplete local snapshots before importing optional code.
        # model_id/model_revision identify the tested source; never download them.
        local_model = os.path.abspath(os.path.expanduser(model_path)) if model_path else ""
        required_files = ("config.json", "model.safetensors")
        if not local_model or not all(
                os.path.isfile(os.path.join(local_model, name)) for name in required_files):
            raise FileNotFoundError(
                "DA3 requires a user-provided local model directory containing "
                "config.json and model.safetensors. Obtain the model yourself from "
                "https://huggingface.co/depth-anything/DA3-BASE and set "
                "DA3_MODEL_PATH (or --depthanythingv3_model_path). "
                "OpenVoxel will not download optional DA3 files."
            )
        if repo_path:
            repo_src = os.path.join(os.path.abspath(repo_path), "src")
            package_dir = os.path.join(repo_src, "depth_anything_3")
            if not os.path.isdir(package_dir):
                raise FileNotFoundError(
                    "DA3 was enabled, but its user-managed source checkout was "
                    f"not found at {package_dir}."
                )
            if repo_src not in sys.path:
                sys.path.insert(0, repo_src)

        try:
            from depth_anything_3.api import DepthAnything3
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "DA3 was enabled, but the optional upstream package or one of "
                "its user-managed dependencies is unavailable. Follow the "
                "optional DA3 setup instructions in README.md."
            ) from exc

        print(
            f"Infer pose-conditioned DA3 depth for {len(todo_indices)} missing "
            f"images. Saved to {depth_root}.")
        model = DepthAnything3.from_pretrained(
            local_model, local_files_only=True).cuda().eval()
        chunk_size = max(1, int(chunk_size))
        for start in tqdm.trange(0, len(cameras), chunk_size):
            end = min(len(cameras), start + chunk_size)
            indices = list(range(start, end))
            if not todo_indices.intersection(indices):
                continue
            images = [_camera_image_numpy(cameras[i]) for i in indices]
            matrices = [_camera_matrices_numpy(cameras[i]) for i in indices]
            extrinsics = np.stack([item[0] for item in matrices])
            intrinsics = np.stack([item[1] for item in matrices])
            prediction = model.inference(
                images,
                extrinsics=extrinsics,
                intrinsics=intrinsics,
                # Umeyama scale alignment is under-constrained for fewer than
                # three cameras. The training loss independently removes one
                # robust global log-scale offset.
                align_to_input_ext_scale=len(indices) >= 3,
                process_res=int(process_res),
                process_res_method="upper_bound_resize",
                ref_view_strategy="middle")
            for local_i, camera_i in enumerate(indices):
                depth = torch.as_tensor(
                    prediction.depth[local_i], device="cuda",
                    dtype=torch.float32)
                save_quantize_depth(depth_root, cameras[camera_i], depth)

        del model
        torch.cuda.empty_cache()

    print("Load the estimated DA3 depths to cameras.")
    load_depth_to_camera(depth_root, cameras, "depthanythingv3")


@torch.no_grad()
def _prepare_mast3r_metric_depth(cameras, depth_root, mast3r_repo_path):
    print(f"Infer depth for {len(cameras)} images. Saved to {depth_root}.")

    assert os.path.exists(mast3r_repo_path), "mast3r repo path: `{mast3r_repo_path}` not found"
    sys.path.insert(0, mast3r_repo_path)

    # Load model
    from mast3r.model import AsymmetricMASt3R
    from dust3r.inference import inference
    from dust3r.cloud_opt.pair_viewer import PairViewer

    mast3r_model = "naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric"
    mast3r_revision = "06e7259f34c3060f322df5cb0c7b9094f57e41fc"
    model = AsymmetricMASt3R.from_pretrained(
        mast3r_model, revision=mast3r_revision).cuda()

    depth_prev = None

    for i in tqdm.trange(len(cameras) - 1):
        cam1 = cameras[i]
        cam2 = cameras[i+1]

        # Inference depth
        image_1 = resize_maxres_divisible(cam1.image[None].cuda(), len=512, divisible=16)
        image_2 = resize_maxres_divisible(cam2.image[None].cuda(), len=512, divisible=16)
        true_shape = np.array([image_1.shape[-2:]], dtype=np.int32)

        image_dicts = [
            dict(img=image_1 * 2 - 1, true_shape=true_shape, idx=0, instance='0'),
            dict(img=image_2 * 2 - 1, true_shape=true_shape, idx=1, instance='1')
        ]
        symmetric_pair = [(image_dicts[0], image_dicts[1]), (image_dicts[1], image_dicts[0])]
        output = inference(symmetric_pair, model, 'cuda', batch_size=1, verbose=False)

        view1, pred1 = output['view1'], output['pred1']
        view2, pred2 = output['view2'], output['pred2']
        pair = PairViewer(view1, view2, pred1, pred2, verbose=False).cuda()
        depth1, depth2 = pair.get_depthmaps()
        pose1, pose2 = pair.get_im_poses()

        rescale = (cam1.position - cam2.position).norm() / (pose1[:3, 3] - pose2[:3, 3]).norm()
        depth1 = (depth1 * rescale).detach().squeeze()
        depth2 = (depth2 * rescale).detach().squeeze()

        # Average with previous result
        if depth_prev is not None:
            depth1 = (depth_prev + depth1) * 0.5

        depth_prev = depth2

        # Save result
        save_quantize_depth(depth_root, cam1, depth1)

    # Save last frame
    save_quantize_depth(depth_root, cam2, depth2)


@torch.no_grad()
def prepare_mast3r_metric_depth(cameras, source_path, mast3r_repo_path):

    depth_root = os.path.join(source_path, "mono_priors", "mast3r_metric_depth")
    os.makedirs(depth_root, exist_ok=True)

    n_todo = len(gather_todo_list(depth_root, cameras, force_rerun=False))
    if n_todo > 0:
        _prepare_mast3r_metric_depth(cameras, depth_root, mast3r_repo_path)

    # Load the estimated depth
    print("Load the estimated depths to cameras.")
    load_depth_to_camera(depth_root, cameras, 'mast3r_metric_depth')
