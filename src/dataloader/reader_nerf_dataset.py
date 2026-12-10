#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE_inria.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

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
import json
import numpy as np
from PIL import Image
from pathlib import Path
import cv2

from src.utils.camera_utils import fov2focal, focal2fov
from .colmap_loader import fetchPly
from .reader_scene_info import CameraInfo, PointCloud, SceneInfo


def parse_principle_point(info, is_cx):
    key = "cx" if is_cx else "cy"
    key_res = "w" if is_cx else "h"
    if f"{key}_p" in info:
        return info[f"{key}_p"]
    if key in info and key_res in info:
        return info[key] / info[key_res]
    return None


def read_a_camera(frame, fovx, fovy, cx_p, cy_p, path, extension, points=None, correspondent=None):
    # Guess the rgb image path and load image
    try:
        image_path = os.path.join(path, frame["file_path"] + extension)
        if not os.path.exists(image_path):
            image_path = os.path.join(path, frame["file_path"])
        image_name = Path(image_path).stem
        # print(extension, image_path)
        # input()
        image = Image.open(image_path)
    except:
        image_path = os.path.join(path, frame["file_path"] + '.jpg')
        # print(image_path)
        # input() 
        if not os.path.exists(image_path):
            image_path = os.path.join(path, frame["file_path"])
        image_name = Path(image_path).stem
        # print(extension, image_path)
        # input()
        image = Image.open(image_path)


    # Load per-frame camera parameters
    fovx = frame.get('camera_angle_x', fovx)
    cx_p = frame.get('cx_p', cx_p)
    cy_p = frame.get('cy_p', cy_p)

    if 'camera_angle_y' in frame:
        fovy = frame['camera_angle_y']
    elif fovy <= 0:
        fovy = focal2fov(fov2focal(fovx, image.size[0]), image.size[1])

    # Load camera-to-world
    c2w = np.array(frame["transform_matrix"])
    # change from OpenGL/Blender camera axes (Y up, Z back) to COLMAP (Y down, Z forward)
    c2w[:3, 1:3] *= -1
    # print(path)
    # input()

    # Compute the world-to-camera transform
    w2c = np.linalg.inv(c2w).astype(np.float32)
    fl_x = fov2focal(fovx, image.size[0])
    fl_y = fov2focal(fovy, image.size[1])

    # print(image_name)
    # input()

    # Load depth if there is
    if "depth_path" in frame:
        depth_path = os.path.join(path, frame["depth_path"])
        depth = Image.open(depth_path)
    elif os.path.exists(os.path.join(path, "depth")):
        depth_path = os.path.join(path, "depth", f"{image_name}.png")
        depth = Image.open(depth_path)
        def focal2fov(focal, length):
            return float(2 * np.arctan(0.5 * length / focal))


        # Parse camera intrinsic
        # K_c = np.loadtxt(path / 'intrinsic' / 'intrinsic_color.txt')[:3, :3]
        K_c = np.array([[fl_x, 0, cx_p * image.size[0]],
                [0, fl_y, cy_p * image.size[1]],
                [0, 0, 1]]).astype(np.float32)
        K_d = np.loadtxt(os.path.join(path, 'intrinsic', 'intrinsic_depth.txt'))[:3, :3]
        H = K_d @ np.linalg.inv(K_c)

        # Pack all scenes
        
        if np.any(np.isnan(c2w)):
            print(f"Invalid camera pose for image {image_name}, skipping this image.")
            return None

        # Process intrinsic
        # fovx = focal2fov(K_d[0,0], 640)
        # fovy = focal2fov(K_d[1,1], 480)
        # cx_p = float(K_d[0, 2] / 640)
        # cy_p = float(K_d[1, 2] / 480)

        # Read image and then align with depth
        # image = Image.open(scene_root / 'color' / f'{fname}.jpg')
        # image = np.array(image)
        # image = cv2.warpPerspective(image, H, (640, 480))

        # Convert warped numpy array back to PIL and keep a shape attribute for downstream code
        # _arr = image
        # if _arr.dtype != np.uint8:
        #     _arr = np.clip(_arr, 0, 255).astype(np.uint8)
        # image = Image.fromarray(_arr)
        # setattr(image, "shape", _arr.shape)

        # # Read depth
        # depth = Image.open(scene_root / 'depth' / f'{fname}.png')
        # assert depth.size == (640, 480)
        # depth = np.array(depth) / 1000.
        # for i in range(480):
        #     for j in range(640):
        #         print(depth[i,j])
        # assert depth.dtype == np.uint16 
        # _arr = depth
        # if _arr.dtype != np.uint16:
        #     _arr = np.clip(_arr, 0, 65535).astype(np.uint16)
        # depth = Image.fromarray(_arr)
        # setattr(depth, "shape", _arr.shape)
        
    else:
        depth_path = ""
        depth = None

    # Load mask if there is
    if "mask_path" in frame:
        mask_path = os.path.join(path, frame["mask_path"])
        mask = Image.open(mask_path)
    else:
        mask_path = ""
        mask = None

    # Load sparse point
    key = f"{image_name}.{extension}"
    try:
        sparse_pt = points[correspondent[key]]
    except:
        sparse_pt = points
    
    # print(w2c, fovx, fovy, cx_p, cy_p, image_name)
    # exit()

    return CameraInfo(
        image_name=image_name,
        w2c=w2c,
        fovx=fovx, fovy=fovy,
        width=image.size[0], height=image.size[1],
        cx_p=cx_p, cy_p=cy_p,
        image=image, image_path=image_path,
        depth=depth, depth_path=depth_path,
        mask=mask, mask_path=mask_path,
        sparse_pt=sparse_pt,
    )

def read_cameras_from_json(path, transformsfile, extension=".jpg", points=None, correspondent=None):

    with open(os.path.join(path, transformsfile)) as json_file:
        contents = json.load(json_file)

    fovx = contents.get("camera_angle_x", 0)
    fovy = contents.get("camera_angle_y", 0)
    if fovx == 0 or fovy == 0:
        fl_x = contents.get("fl_x", 0)
        fl_y = contents.get("fl_y", 0)
        w = contents.get("w", 0)
        h = contents.get("h", 0)
        fovx = focal2fov(fl_x, w)
        fovy = focal2fov(fl_y, h)
    cx_p = parse_principle_point(contents, is_cx=True)
    cy_p = parse_principle_point(contents, is_cx=False)
    frames = contents["frames"]

    # print(fovx, fovy, cx_p, cy_p)
    # input()

    cam_infos = [
        read_a_camera(frame, fovx, fovy, cx_p, cy_p, path, extension, points, correspondent)
        for idx, frame in enumerate(frames)]

    return cam_infos

def read_nerf_dataset(path, extension, test_every, eval):
    # Read SfM sparse points if there is
    point_cloud = None
    correspondent = None

    ply_path = os.path.join(path, "points3D.ply") if os.path.exists(os.path.join(path, "points3D.ply")) \
        else os.path.join(path, "points3d.ply") 
    if os.path.exists(ply_path):
        try :
            points, colors, normals = fetchPly(ply_path, load_normals=True)
        except :
            points, colors= fetchPly(ply_path)
            normals = None
        point_cloud = PointCloud(
            points=points,
            colors=colors,
            normals=normals,
            ply_path=ply_path)
    # print(point_cloud.points.shape)
    # print(point_cloud.points.min(axis=0), point_cloud.points.max(axis=0))
    if point_cloud is not None:
        points_min = point_cloud.points.min(axis=0)
        points_max = point_cloud.points.max(axis=0)
    # input()
    cor_path = os.path.join(path, "points_correspondent.json")
    if os.path.exists(cor_path):
        assert point_cloud is not None
        with open(cor_path) as f:
            correspondent = json.load(f)

    # Load train/test camera info
    if os.path.exists(os.path.join(path, "transforms_train.json")):
        train_cam_infos = read_cameras_from_json(
            path, "transforms_train.json", extension, points, correspondent)
        test_cam_infos = read_cameras_from_json(
            path, "transforms_test.json", extension, points, correspondent)
        if not eval:
            train_cam_infos.extend(test_cam_infos)
            test_cam_infos = []
    else:
        train_cam_infos = read_cameras_from_json(
            path, "transforms.json", extension, points, correspondent)
        test_cam_infos = []
        if eval:
            test_cam_infos = [c for idx, c in enumerate(train_cam_infos) if idx % test_every == 0]
            train_cam_infos = [c for idx, c in enumerate(train_cam_infos) if idx % test_every != 0]

    # Parse main scene bound
    nerf_normalization_path = os.path.join(path, "nerf_normalization.json")
    if os.path.isfile(nerf_normalization_path):
        with open(nerf_normalization_path) as f:
            nerf_normalization = json.load(f)
        suggested_center = np.array(nerf_normalization["center"], dtype=np.float32)
        suggested_radius = np.array(nerf_normalization["radius"], dtype=np.float32)
        suggested_bounding = np.stack([
            suggested_center - suggested_radius,
            suggested_center + suggested_radius,
        ])
    else:
        # Use 3DGS's setup for synthetic blender scene bound

        if point_cloud is not None:
            center = (points_min + points_max) / 2
            radius = np.linalg.norm(points_max - points_min) / 2
            suggested_bounding = np.stack([
                center - radius,
                center + radius,
            ])

        else:
            suggested_bounding = np.array([
                [-1.5, -1.5, -1.5],
                [1.5, 1.5, 1.5],
            ], dtype=np.float32)
    print(suggested_bounding)
    # input()
    # Pack scene info
    scene_info = SceneInfo(
        train_cam_infos=train_cam_infos,
        test_cam_infos=test_cam_infos,
        suggested_bounding=suggested_bounding,
        point_cloud=point_cloud)
    return scene_info
