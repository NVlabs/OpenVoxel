# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

'''
Reference: KinectFusion algorithm.
'''

import numpy as np
import time
import torch
import gc


def compute_iou(t1, t2):
    # convert inputs to 1d long tensors and get unique elements
    # t1 = torch.unique(torch.as_tensor(t1, dtype=torch.long))
    # t2 = torch.unique(torch.as_tensor(t2, dtype=torch.long))
    # compute intersection count
    intersect = torch.isin(t2, t1)
    inter = torch.sum(intersect).float()

    # union = |t1| + |t2| - intersection
    union = t1.numel() + t2.numel() - inter
    intersected = t2[intersect]
    # avoid division by zero
    return (inter / union, intersected) if union > 0 else (torch.tensor(0.0), None)

class Fuser:
    def __init__(self,
            xyz,
            bandwidth,
            use_trunc=True,
            fuse_tsdf=True,
            feat_dim=0,
            alpha_thres=0.5,
            crop_border=0.0,
            normal_weight=False,
            depth_weight=False,
            border_weight=False,
            max_norm_dist=10.,
            use_half=False):
        assert len(xyz.shape) == 2
        assert xyz.shape[1] == 3
        self.xyz = xyz
        self.bandwidth = bandwidth
        self.use_trunc = use_trunc
        self.fuse_tsdf = fuse_tsdf
        self.feat_dim = feat_dim
        self.alpha_thres = alpha_thres
        self.crop_border = crop_border
        self.normal_weight = normal_weight
        self.depth_weight = depth_weight
        self.border_weight = border_weight
        self.max_norm_dist = max_norm_dist


        self.dtype = torch.float16 if use_half else torch.float32
        self.weight = torch.zeros([len(xyz), 1], dtype=self.dtype, device="cuda")
        self.feat = torch.zeros([len(xyz), feat_dim], dtype=self.dtype, device="cuda")
        if self.fuse_tsdf:
            self.sd_val = torch.zeros([len(xyz), 1], dtype=self.dtype, device="cuda")
        else:
            self.sd_val = None

    def integrate(self, cam, depth, feat=None, alpha=None):
        # Project grid points to image
        xyz_uv = cam.project(self.xyz)
        
        # Filter points projected outside
        filter_idx = torch.where((xyz_uv.abs() <= 1-self.crop_border).all(-1))[0]
        valid_idx = filter_idx
        valid_xyz = self.xyz[filter_idx]
        valid_uv = xyz_uv[filter_idx]
        # print(valid_uv)
        # input()


        
        # Compute projective sdf
        valid_frame_depth = torch.nn.functional.grid_sample(
            depth.view(1,1,*depth.shape[-2:]),
            valid_uv.view(1,1,-1,2),
            mode='bilinear',
            align_corners=False).flatten()
        valid_xyz_depth = (valid_xyz - cam.position) @ cam.lookat
        valid_sdf = valid_frame_depth - valid_xyz_depth
        # print(valid_sdf.max())
        # print(valid_sdf.min())
        # print(valid_sdf)

        # input()
        
        if self.use_trunc:
            # Filter occluded
            filter_idx = torch.where(valid_sdf >= -self.bandwidth)[0]
            valid_idx = valid_idx[filter_idx]
            valid_uv = valid_uv[filter_idx]
            valid_frame_depth = valid_frame_depth[filter_idx]
            valid_sdf = valid_sdf[filter_idx]

            # Init weighting
            w = torch.ones_like(valid_frame_depth)
        else:
            norm_dist = (1 / self.bandwidth) * valid_sdf.abs()
            w = torch.exp(-norm_dist.clamp_max(self.max_norm_dist))

        # Truncation & normalization
        valid_sdf = (valid_sdf / self.bandwidth).clamp(-1, 1)

        # Alpha filtering
        if alpha is not None:
            valid_alpha = torch.nn.functional.grid_sample(
                alpha.view(1,1,*alpha.shape[-2:]),
                valid_uv.view(1,1,-1,2),
                mode='bilinear',
                align_corners=False).flatten()
            w *= valid_alpha

            filter_idx = torch.where(valid_sdf.abs() <= self.bandwidth)[0]
            valid_idx = valid_idx[filter_idx]
            valid_uv = valid_uv[filter_idx]
            valid_frame_depth = valid_frame_depth[filter_idx]
            valid_sdf = valid_sdf[filter_idx]
            w = w[filter_idx]

        # Compute geometric weighting
        if self.depth_weight:
            w *= 1 / valid_frame_depth.clamp_min(0.1)

        if self.normal_weight:
            normal = cam.depth2normal(depth)
            rd = torch.nn.functional.normalize(cam.depth2pts(depth) - cam.position.view(3,1,1), dim=0)
            cos_theta = (normal * rd).sum(0).clamp_min(0)
            valid_cos_theta = torch.nn.functional.grid_sample(
                cos_theta.view(1,1,*cos_theta.shape[-2:]),
                valid_uv.view(1,1,-1,2),
                mode='bilinear',
                align_corners=False).flatten()
            w *= valid_cos_theta

        if self.border_weight:
            # The image center get 1.0; corners get 0.1
            w *= 1 / (1 + 9/np.sqrt(2) * valid_uv.square().sum(1).sqrt())
        
        # Reshape integration weight
        w = w.unsqueeze(-1).to(self.dtype)

        # Integrate weight
        self.weight[valid_idx] += w

        # Integrate tsdf
        if self.fuse_tsdf:
            valid_sdf = valid_sdf.unsqueeze(-1).to(self.dtype)
            self.sd_val[valid_idx] += w * valid_sdf

        # Sample feature
        # print(w)
        if self.feat_dim > 0:
            valid_feat = torch.nn.functional.grid_sample(
                feat.view(1,self.feat_dim,*feat.shape[-2:]).to(self.dtype),
                valid_uv.view(1,1,-1,2).to(self.dtype),
                mode='bilinear',
                align_corners=False)[0,:,0].T
            self.feat[valid_idx] += w * valid_feat

    @property
    def feature(self):
        return self.feat / self.weight

    @property
    def tsdf(self):
        return self.sd_val / self.weight




class GroupFuser:
    def __init__(self,
            xyz,
            bandwidth,
            use_trunc=True,
            fuse_tsdf=True,
            feat_dim=0,
            alpha_thres=0.5,
            crop_border=0.0,
            normal_weight=False,
            depth_weight=False,
            border_weight=False,
            max_norm_dist=10.,
            use_half=False,
            vox_sizes = None):
        assert len(xyz.shape) == 2
        assert xyz.shape[1] == 3
        self.xyz = xyz
        self.bandwidth = bandwidth
        self.use_trunc = use_trunc
        self.fuse_tsdf = fuse_tsdf
        self.feat_dim = feat_dim
        self.alpha_thres = alpha_thres
        self.crop_border = crop_border
        self.normal_weight = normal_weight
        self.depth_weight = depth_weight
        self.border_weight = border_weight
        self.max_norm_dist = max_norm_dist
        self.vox_sizes = vox_sizes

        self.dtype = torch.float16 if use_half else torch.float32
        self.weight = torch.zeros([len(xyz), 1], dtype=self.dtype, device="cuda")
        self.observed_views = torch.zeros([len(xyz), 1], dtype=self.dtype, device="cuda")
        self.distanace_weight = torch.zeros([len(xyz), 1], dtype=self.dtype, device="cuda")
        self.feat = torch.zeros([len(xyz), feat_dim], dtype=self.dtype, device="cuda")
        self.feat_tmp = torch.zeros([len(xyz), 4], dtype=self.dtype, device="cuda")
        self.uncertainty = torch.ones([len(xyz), 1], dtype=self.dtype, device="cuda")
        if self.fuse_tsdf:
            self.sd_val = torch.zeros([len(xyz), 1], dtype=self.dtype, device="cuda")
        else:
            self.sd_val = None
        self.groups = self.Groups()
        self.samllest_depth_dist = torch.ones([len(xyz)], dtype=self.dtype, device="cuda") * 10000000
    def load_from_previous(self, load_path):
        checkpoint = torch.load(load_path, weights_only=False)
        self.feat.copy_(checkpoint["feat"].to(self.dtype))
        self.weight.copy_(checkpoint["weight"].to(self.dtype))
        self.observed_views.copy_(checkpoint["observed_views"].to(self.dtype))
        self.groups = checkpoint["groups"]
    def first_round_fusion(self, cam, depth, feat=None, projected_centers=None, projected_ids=None, distances = None, object_ids = None):
        # Initialize feat_tmp
        self.feat_tmp = torch.zeros_like(self.feat_tmp)
        self.feat_tmp[:,:3] = self.xyz
        self.dis_w_tmp = torch.zeros_like(self.distanace_weight)

        # Ensure current labels of each point in feat_tmp
        # for obj_id, obj in self.groups.objects.items():
        #     center = torch.tensor(obj['center'], device=self.feat_tmp.device)
            
            
            # radius = obj['radius']
            # distances = torch.norm(self.feat_tmp[:, :3] - self.feat - center, dim=1)
            # inside_sphere = (distances <= radius)
            # self.feat_tmp[inside_sphere.nonzero(), -1] = obj_id

        # calculate displacement to find id labels
        if self.groups.objects != {}:
            # new_voxel_positions = self.xyz - self.feature
            # centers = torch.tensor([obj['center'] for obj in self.groups.objects.values()], device='cuda')
            # centers = torch.cat([obj['center'].unsqueeze(0) for obj in self.groups.objects.values()],0).float()
            # Find the nearest object center for each new position
            # distances = torch.cdist(new_voxel_positions, centers)
            # nearest_object_indices = distances.argmin(dim=1)
            

            # ids = object_ids
            
            # print(self.groups.objects.keys())
            # input()


            # ids[distances.min(dim=1).values > 50 * self.bandwidth] = 0
            # mask_zero = (self.feat == 0).all(dim=1)
            # ids[mask_zero] = 0
            self.feat_tmp[:, -1] = object_ids

        xyz_uv = cam.project(self.xyz)

        

        
        
        # Filter points projected outside
        filter_idx = torch.where((xyz_uv.abs() <= 1-self.crop_border).all(-1))[0]
        # further filter by feat>0 at projected pixel
        if feat is not None:
            uv_sel = xyz_uv[filter_idx] 
            sampled = torch.nn.functional.grid_sample(
                feat.view(1,1,*feat.shape[-2:]).to(self.dtype),
                uv_sel.view(1,1,-1,2).to(self.dtype),
                mode='nearest',
                align_corners=False
            ).flatten()
            # print(sampled)
            keep = sampled > 0
            filter_idx = filter_idx[keep]

        # print(filter_idx.shape)

        # filter_idx = filter_idx[occlusion_mask[filter_idx]]

        # print(filter_idx.shape)
        valid_idx = filter_idx.clone()
        valid_xyz = self.xyz[filter_idx]
        valid_uv = xyz_uv[filter_idx]
        # valid_uncertainty = self.uncertainty[filter_idx]
        # print(valid_uv)
        # input()


        
        # Compute projective sdf
        valid_frame_depth = torch.nn.functional.grid_sample(
            depth.view(1,1,*depth.shape[-2:]),
            valid_uv.view(1,1,-1,2),
            mode='bilinear',
            align_corners=False).flatten()
        valid_xyz_depth = (valid_xyz - cam.position) @ cam.lookat
        valid_sdf = valid_frame_depth - valid_xyz_depth
        # print(valid_sdf.max())
        # print(valid_sdf.min())
        # print(valid_sdf)

        # input()

        # Compute depth (distance along camera’s view direction) for each voxel point
        points_depth = ((valid_xyz - cam.position) @ cam.lookat).squeeze()  # shape: (N,)
        # Convert normalized uv coords back to pixel positions and filter out occluded duplicates
        width = depth.shape[-1]
        height = depth.shape[-2]
        pixel_coords = ((valid_uv + 1) / 2) * torch.tensor([width, height], device=depth.device, dtype=valid_uv.dtype)
        pixel_coords = pixel_coords.round().long()

        

        # Map each pixel position to a linear index
        linear_idx = pixel_coords[:, 1] * width + pixel_coords[:, 0]

        # For each pixel, determine the minimum depth (i.e. the front-most voxel)
        unique_pixels, inv_indices = torch.unique(linear_idx, return_inverse=True)
        min_depth = torch.empty(unique_pixels.shape[0], device=depth.device, dtype=points_depth.dtype)
        # Parallel computation of minimum depth per unique pixel using scatter_reduce_
        min_depth = torch.full((unique_pixels.shape[0],), float('inf'), device=points_depth.device, dtype=points_depth.dtype)
        min_depth.scatter_reduce_(0, inv_indices, points_depth, reduce="amin", include_self=True)

        # print(min_depth.shape)
        # print(points_depth.shape)
        # input()



        # Create a mask that keeps only those points that are nearest to the camera per pixel
        depth_distance = (points_depth - min_depth[inv_indices]).abs()
        
        if self.use_trunc:
            # Filter occluded
            depth_idx = filter_idx.clone()
            if self.vox_sizes is not None:
                filter_idx = torch.where(valid_sdf.abs() < 2.0*self.vox_sizes[valid_idx])[0]
            else:
                filter_idx = torch.where(valid_sdf.abs() <= 10*self.bandwidth)[0]
            depth_idx = depth_idx[filter_idx]

            
            # print((depth_distance < 100).shape)
            # print((self.samllest_depth_dist[filter_idx]).shape)
            # print()
            # occlusion_mask = (depth_distance < 1e-6)[filter_idx] & (depth_distance[filter_idx] < self.samllest_depth_dist[depth_idx])
            occlusion_mask = torch.where((depth_distance)[filter_idx] < 1.0*self.vox_sizes[filter_idx])[0]
            # print(occlusion_mask)
            # input()
            # occlusion_mask = torch.ones_like(occlusion_mask, dtype=torch.bool)
            self.samllest_depth_dist[depth_idx] = torch.min(depth_distance[filter_idx], self.samllest_depth_dist[depth_idx]).to(self.dtype)
            # self.samllest_depth_dist[filter_idx] = samllest_depth_dist

            ### Filter out occluded points
            # filter_idx = filter_idx[occlusion_mask]
            # print(filter_idx.shape)


            valid_idx = valid_idx[filter_idx]
            # print(valid_idx)
            # input()
            valid_uv = valid_uv[filter_idx]
            valid_frame_depth = valid_frame_depth[filter_idx]
            valid_sdf = valid_sdf[filter_idx]
            # valid_uncertainty = valid_uncertainty[filter_idx]

            

            # Init weighting
            w = torch.ones_like(valid_frame_depth)
        

        # Truncation & normalization
        valid_sdf = (valid_sdf / self.bandwidth).clamp(-1, 1)

        

        # Compute geometric weighting
        if self.depth_weight:
            w *= 1 / valid_frame_depth.clamp_min(0.1)

        if self.normal_weight:
            normal = cam.depth2normal(depth)
            rd = torch.nn.functional.normalize(cam.depth2pts(depth) - cam.position.view(3,1,1), dim=0)
            cos_theta = (normal * rd).sum(0).clamp_min(0)
            valid_cos_theta = torch.nn.functional.grid_sample(
                cos_theta.view(1,1,*cos_theta.shape[-2:]),
                valid_uv.view(1,1,-1,2),
                mode='bilinear',
                align_corners=False).flatten()
            w *= valid_cos_theta

        if self.border_weight:
            # The image center get 1.0; corners get 0.1
            w *= 1 / (1 + 9/np.sqrt(2) * valid_uv.square().sum(1).sqrt())
        
        # Reshape integration weight
        w = w.unsqueeze(-1).to(self.dtype)
        # print(w.shape)
        # print(self.distanace_weight[filter_idx].shape)
        self.dis_w_tmp[valid_idx] = w
        # input()

        

        # Integrate tsdf
        if self.fuse_tsdf:
            valid_sdf = valid_sdf.unsqueeze(-1).to(self.dtype)
            self.sd_val[valid_idx] += w * valid_sdf

        # Sample feature
        # print(valid_uv)
        # input()
        if self.feat_dim > 0:
            valid_feat = torch.nn.functional.grid_sample(
                feat.view(1,1,*feat.shape[-2:]).to(self.dtype),
                valid_uv.view(1,1,-1,2).to(self.dtype),
                mode='nearest',
                align_corners=False)[0,:,0].T

            # print(projected_centers)
            # print(projected_ids)
            # print(valid_idx)
            # print(valid_feat)
            ### then for each unique object id in project_ids, check if project centers with this id 
            ### overlaps with any unique id in valid_feat from valid_idx with over 0.7 iou
            self.feat_tmp[valid_idx, -1] = valid_feat.squeeze()
            valid_feat_tmp = valid_feat.clone()
            if (projected_centers is not None) and (projected_ids is not None):
                for pid in torch.unique(projected_ids):
                    if pid == 0:
                        continue
                    proj_mask = (projected_ids == pid).squeeze().int()
                    # proj_mask_idx = projected_ids[proj_mask]
                    # print(proj_mask_idx)
                    proj_centers = projected_centers[proj_mask.nonzero(as_tuple=True)]
                    if len(proj_centers) == 0:
                        continue
                    for qid in torch.unique(valid_feat):
                        if qid == 0:
                            continue
                        valid_mask = (valid_feat == qid).squeeze().int()
                        valid_centers = valid_idx[valid_mask.nonzero(as_tuple=True)]
                        # valid_centers = self.feat_tmp[valid_idx][valid_mask][:,:3]
                        # print(valid_centers)
                        # print(proj_centers)
                        if len(valid_centers) == 0:
                            continue

                        iou, intersected = compute_iou(proj_centers, valid_centers)
                        # print(f"ID {pid} has IOU {iou}")
                        # if iou > 0.1:
                        # print(pid, qid)

                        if intersected is not None:
                            
                            if iou > 0.2:
                                valid_feat_tmp[valid_mask.nonzero(as_tuple=True)] = int(pid)
                                self.feat_tmp[valid_centers,-1] = int(pid)
                                # print(valid_centers)
                                # print(pid,qid)
                                # input()
                                # print(qid)
                            else:
                                self.feat_tmp[valid_centers,-1] = int(qid)
                                if len(intersected)>0:
                                    # Get max_area for both classes
                                    pid_area = self.groups.objects[int(pid)]["max_area"]
                                    # print(pid_area)
                                    try:
                                        q_max = self.groups.objects[int(qid)]["max_area"]
                                        qid_area = max(q_max, (feat == qid).sum())
                                    except KeyError:
                                        qid_area = (feat == qid).sum()
                                    # print(qid_area)
                                    # Assign to class with smaller max_area
                                    if pid_area < qid_area:
                                        self.feat_tmp[(object_ids==pid),-1] = int(pid)
                                        # valid_feat[valid_mask.nonzero(as_tuple=True)] = int(pid)
                                    # else:
                                    #     self.feat_tmp[valid_centers,-1] = int(qid)
                                        # continue
                                # else:
                                #     self.feat_tmp[valid_centers,-1] = int(qid)
                            # break
                            # print(f"ID {pid}, {qid} has IOU {iou}")
                    #     # input()
            # input()
            valid_feat = valid_feat_tmp

            # self.feat_tmp[valid_idx, -1] = valid_feat.squeeze()
            # print(valid_feat)

        # Calculate center point for each label

        unique_labels, counts = torch.unique(self.feat_tmp[:, -1], return_counts=True)
        # unique_labels, counts = torch.unique(valid_feat.squeeze(), return_counts=True)
        sorted_indices = torch.argsort(counts, descending=True)
        unique_labels = unique_labels[sorted_indices]
        # time_start = time.time()
        # if 0 not in unique_labels:
        #     unique_labels = torch.cat([torch.tensor([0], device=unique_labels.device, dtype=unique_labels.dtype), unique_labels])
        # time_end = time.time()
        # print(f"Time taken for unique labels: {time_end - time_start:.4f} seconds")
        # print(unique_labels)
        # input()

        # input()
        for label in unique_labels:
            if label == 0:
                if label.item() not in self.groups.objects:
                    self.groups.add_object(
                        object_id=label.item(),
                        center=torch.Tensor([0,0,0]).half().cuda(),
                        radius=self.bandwidth,
                        features=[],
                        w=1,
                        max_area=0
                    )
                continue  # Skip background
            label_area = (feat == label).sum()
            # print(label_area)
            label_mask = (self.feat_tmp[:, -1] == label)
            label_points = self.feat_tmp[label_mask, :3]
            # w_now = w[label_mask]
            # print(label)
            # print(label_points.shape)
            # input()
            center_point = label_points.mean(dim=0)
            label_cnt = (valid_feat == label).sum()
            # print(label_cnt)
            # label_cnt = label_points.shape[0]
            if label_cnt <= 50:
                continue
            # print(label_cnt)

            # label_cnt = 1


            # Check if object ID already exists
            if label.item() not in self.groups.objects:
                beta_obj = 0
                self.groups.add_object(
                    object_id=label.item(),
                    center=center_point,
                    radius=self.bandwidth,
                    features=[],
                    w=label_cnt,
                    max_area=label_area
                )
            else: # Update center point
                # center_shift = torch.tensor(center_point) - torch.tensor(self.groups.objects[label.item()]['center'])
                beta_obj = 0.95**(label_cnt/(self.groups.objects[label.item()]['w'] + label_cnt))
                # beta_obj = 0.95
                # print(beta_obj)
                center_new = beta_obj * self.groups.objects[label.item()]['center'] + (1-beta_obj)*center_point
                # center_new  = self.groups.objects[label.item()]['center']*(self.groups.objects[label.item()]['w']/(self.groups.objects[label.item()]['w'] + label_cnt)) + (center_point)*(label_cnt/(self.groups.objects[label.item()]['w'] + label_cnt))
                # print(center_new)
                # center_new = center_point
                update_weight = 1/(self.groups.objects[label.item()]['views']+1)
                self.groups.update_object(
                    object_id=label.item(),
                    center= center_new,
                    w = self.groups.objects[label.item()]['w']*(1-update_weight) + label_cnt*update_weight,
                    max_area=max(label_area, self.groups.objects[label.item()]['max_area'])
                )
                # print("not new")

            # Calculate distance of each point to the center
            beta_g = 0.95**(label_cnt/(self.weight[label_mask] + label_cnt))
            # beta_g = beta_obj
            # beta_g = 1-(label_cnt/(self.weight[label_mask] + label_cnt))
            # beta_g = 0.95
            # print(beta_g)

            distances = (label_points - torch.tensor(self.groups.objects[label.item()]['center'], device=label_points.device)).to(self.dtype)
            # print(self.groups.objects[label.item()]['center']-center_point)
            # input()
            # distances = (label_points - torch.tensor(center_point, device=label_points.device)).to(self.dtype)
            # print(self.groups.objects[label.item()]['center'])
            already_observed = self.observed_views[label_mask].nonzero(as_tuple=True)
            # print(self.observed_views[label_mask])
            # print(first_observed)
            # self.feat_tmp[label_mask,:self.feat_dim] = distances*self.dis_w_tmp[label_mask]
            self.feat_tmp[label_mask,:self.feat_dim] = distances
            # if len(already_observed[0]) > 0:
            #     self.feat_tmp[label_mask,:self.feat_dim][already_observed] = ((self.feat[label_mask,:self.feat_dim]) * beta_g + distances * (1 - beta_g))[already_observed]
            self.feat[label_mask,:self.feat_dim] = self.feat_tmp[label_mask,:self.feat_dim]
            # self.feat[label_mask,:self.feat_dim] += distances * self.dis_w_tmp[label_mask]
            # self.feat[label_mask] = distances

            # self.feat[label_mask] = (self.feat[label_mask])*(self.weight[label_mask]/ (self.weight[label_mask] + label_cnt)) + distances * ((label_cnt)/ (self.weight[label_mask] + label_cnt)) 
            # self.feat[label_mask] = distances.to(self.dtype)

            
            # print(distances)
            # input()
        

            # Integrate weight
            g_weight = 1/(self.observed_views[label_mask] + 1)
            self.weight[label_mask] = self.weight[label_mask]*(1-g_weight) + label_cnt*g_weight
            self.observed_views[label_mask] += 1
            # print(self.weight[label_mask])
            # input()
            # torch.cuda.empty_cache()
            # gc.collect()
        # self.feat[valid_idx] /=  self.weight[valid_idx]
        self.distanace_weight += self.dis_w_tmp


    def integrate(self, cam, depth, feat=None, alpha=None, overlap = None):
        # Initialize feat_tmp
        self.feat_tmp = torch.zeros_like(self.feat_tmp)
        self.feat_tmp[:,:3] = self.xyz
        self.dis_w_tmp = torch.zeros_like(self.distanace_weight)

        # Ensure current labels of each point in feat_tmp
        # for obj_id, obj in self.groups.objects.items():
        #     center = torch.tensor(obj['center'], device=self.feat_tmp.device)
            
            
            # radius = obj['radius']
            # distances = torch.norm(self.feat_tmp[:, :3] - self.feat - center, dim=1)
            # inside_sphere = (distances <= radius)
            # self.feat_tmp[inside_sphere.nonzero(), -1] = obj_id

        # calculate displacement to find id labels
        if self.groups.objects != {}:
            new_voxel_positions = self.xyz - self.feature
            # centers = torch.tensor([obj['center'] for obj in self.groups.objects.values()], device='cuda')
            centers = torch.cat([obj['center'].unsqueeze(0) for obj in self.groups.objects.values()],0).float()
            # Find the nearest object center for each new position
            distances = torch.cdist(new_voxel_positions, centers)
            nearest_object_indices = distances.argmin(dim=1)
            

            ids = torch.tensor(list(self.groups.objects.keys()), device='cuda')[nearest_object_indices]
            # if overlap is not None:
            if overlap is not None and len(overlap) > 0:
                # For each overlapping group, collapse all IDs to the smallest one in that group
                for group in overlap:
                    # Find the smallest ID in this overlap group
                    min_id = min(group)
                    # Replace every occurrence of other IDs in this group with the smallest ID
                    for oid in group:
                        if oid != min_id:
                            ids[ids == oid] = min_id
                            self.feat[ids == oid] += (self.groups.objects[min_id]['center'] - self.groups.objects[oid]['center']).to(self.feature.dtype)
                            self.groups.delete_object(oid)
                            feat[feat == oid] = min_id
            # print(self.groups.objects.keys())
            # input()


            ids[distances.min(dim=1).values > 50 * self.bandwidth] = 0
            mask_zero = (self.feat == 0).all(dim=1)
            ids[mask_zero] = 0
            self.feat_tmp[:, -1] = ids

        xyz_uv = cam.project(self.xyz)

        

        
        
        # Filter points projected outside
        filter_idx = torch.where((xyz_uv.abs() <= 1-self.crop_border).all(-1))[0]
        # further filter by feat>0 at projected pixel
        if feat is not None:
            uv_sel = xyz_uv[filter_idx] 
            sampled = torch.nn.functional.grid_sample(
                feat.view(1,1,*feat.shape[-2:]).to(self.dtype),
                uv_sel.view(1,1,-1,2).to(self.dtype),
                mode='nearest',
                align_corners=False
            ).flatten()
            # print(sampled)
            keep = sampled > 0
            filter_idx = filter_idx[keep]

        # print(filter_idx.shape)

        # filter_idx = filter_idx[occlusion_mask[filter_idx]]

        # print(filter_idx.shape)
        valid_idx = filter_idx.clone()
        valid_xyz = self.xyz[filter_idx]
        valid_uv = xyz_uv[filter_idx]
        # valid_uncertainty = self.uncertainty[filter_idx]
        # print(valid_uv)
        # input()


        
        # Compute projective sdf
        valid_frame_depth = torch.nn.functional.grid_sample(
            depth.view(1,1,*depth.shape[-2:]),
            valid_uv.view(1,1,-1,2),
            mode='bilinear',
            align_corners=False).flatten()
        valid_xyz_depth = (valid_xyz - cam.position) @ cam.lookat
        valid_sdf = valid_frame_depth - valid_xyz_depth
        # print(valid_sdf.max())
        # print(valid_sdf.min())
        # print(valid_sdf)

        # input()

        # Compute depth (distance along camera’s view direction) for each voxel point
        points_depth = ((valid_xyz - cam.position) @ cam.lookat).squeeze()  # shape: (N,)
        # Convert normalized uv coords back to pixel positions and filter out occluded duplicates
        width = depth.shape[-1]
        height = depth.shape[-2]
        pixel_coords = ((valid_uv + 1) / 2) * torch.tensor([width, height], device=depth.device, dtype=valid_uv.dtype)
        pixel_coords = pixel_coords.round().long()

        

        # Map each pixel position to a linear index
        linear_idx = pixel_coords[:, 1] * width + pixel_coords[:, 0]

        # For each pixel, determine the minimum depth (i.e. the front-most voxel)
        unique_pixels, inv_indices = torch.unique(linear_idx, return_inverse=True)
        min_depth = torch.empty(unique_pixels.shape[0], device=depth.device, dtype=points_depth.dtype)
        # Parallel computation of minimum depth per unique pixel using scatter_reduce_
        min_depth = torch.full((unique_pixels.shape[0],), float('inf'), device=points_depth.device, dtype=points_depth.dtype)
        min_depth.scatter_reduce_(0, inv_indices, points_depth, reduce="amin", include_self=True)

        # print(min_depth.shape)
        # print(points_depth.shape)
        # input()



        # Create a mask that keeps only those points that are nearest to the camera per pixel
        depth_distance = (points_depth - min_depth[inv_indices]).abs()
        
        if self.use_trunc:
            # Filter occluded
            depth_idx = filter_idx.clone()
            if self.vox_sizes is not None:
                filter_idx = torch.where(valid_sdf.abs() < 1.0*self.vox_sizes[filter_idx])[0]
            else:
                filter_idx = torch.where(valid_sdf.abs() <= 10*self.bandwidth)[0]
            depth_idx = depth_idx[filter_idx]

            
            # print((depth_distance < 100).shape)
            # print((self.samllest_depth_dist[filter_idx]).shape)
            # print()
            # occlusion_mask = (depth_distance < 1e-6)[filter_idx] & (depth_distance[filter_idx] < self.samllest_depth_dist[depth_idx])
            occlusion_mask = (depth_distance)[filter_idx] < 2.0*self.vox_sizes[filter_idx]
            # print(occlusion_mask)
            # occlusion_mask = torch.ones_like(occlusion_mask, dtype=torch.bool)
            self.samllest_depth_dist[depth_idx] = torch.min(depth_distance[filter_idx], self.samllest_depth_dist[depth_idx]).to(self.dtype)
            # self.samllest_depth_dist[filter_idx] = samllest_depth_dist
            

            # Filter out occluded points
            filter_idx = filter_idx[occlusion_mask]


            valid_idx = valid_idx[filter_idx]
            valid_uv = valid_uv[filter_idx]
            valid_frame_depth = valid_frame_depth[filter_idx]
            valid_sdf = valid_sdf[filter_idx]
            # valid_uncertainty = valid_uncertainty[filter_idx]

            # Init weighting
            w = torch.ones_like(valid_frame_depth)
        # if True:
        else:
            # Filter occluded
            depth_idx = filter_idx.clone()
            if self.vox_sizes is not None:
                filter_idx = torch.where(valid_sdf.abs() < 10.0*self.vox_sizes[filter_idx])[0]
            else:
                filter_idx = torch.where(valid_sdf.abs() <= 10000*self.bandwidth)[0]
            depth_idx = depth_idx[filter_idx]

            
            # print((depth_distance < 100).shape)
            # print((self.samllest_depth_dist[filter_idx]).shape)
            # print()
            occlusion_mask = (depth_distance < 10000)[filter_idx] & (depth_distance[filter_idx] < self.samllest_depth_dist[depth_idx])
            self.samllest_depth_dist[depth_idx] = torch.min(depth_distance[filter_idx], self.samllest_depth_dist[depth_idx]).to(self.dtype)
            # self.samllest_depth_dist[filter_idx] = samllest_depth_dist
            

            # Filter out occluded points
            filter_idx = filter_idx[occlusion_mask]


            valid_idx = valid_idx[filter_idx]
            valid_uv = valid_uv[filter_idx]
            valid_frame_depth = valid_frame_depth[filter_idx]
            valid_sdf = valid_sdf[filter_idx]
            # valid_uncertainty = valid_uncertainty[filter_idx]

            # Init weighting
            w = torch.ones_like(valid_frame_depth)

        # Truncation & normalization
        valid_sdf = (valid_sdf / self.bandwidth).clamp(-1, 1)

        # Alpha filtering
        if alpha is not None:
            valid_alpha = torch.nn.functional.grid_sample(
                alpha.view(1,1,*alpha.shape[-2:]),
                valid_uv.view(1,1,-1,2),
                mode='bilinear',
                align_corners=False).flatten()
            w *= valid_alpha

            filter_idx = torch.where(valid_alpha >= self.alpha_thres)[0]
            valid_idx = valid_idx[filter_idx]
            valid_uv = valid_uv[filter_idx]
            valid_frame_depth = valid_frame_depth[filter_idx]
            valid_sdf = valid_sdf[filter_idx]
            w = w[filter_idx]

        # Compute geometric weighting
        if self.depth_weight:
            w *= 1 / valid_frame_depth.clamp_min(0.1)

        if self.normal_weight:
            normal = cam.depth2normal(depth)
            rd = torch.nn.functional.normalize(cam.depth2pts(depth) - cam.position.view(3,1,1), dim=0)
            cos_theta = (normal * rd).sum(0).clamp_min(0)
            valid_cos_theta = torch.nn.functional.grid_sample(
                cos_theta.view(1,1,*cos_theta.shape[-2:]),
                valid_uv.view(1,1,-1,2),
                mode='bilinear',
                align_corners=False).flatten()
            w *= valid_cos_theta

        if self.border_weight:
            # The image center get 1.0; corners get 0.1
            w *= 1 / (1 + 9/np.sqrt(2) * valid_uv.square().sum(1).sqrt())
        
        # Reshape integration weight
        w = w.unsqueeze(-1).to(self.dtype)
        # print(w.shape)
        # print(self.distanace_weight[filter_idx].shape)
        self.dis_w_tmp[filter_idx] = w
        # input()

        

        # Integrate tsdf
        if self.fuse_tsdf:
            valid_sdf = valid_sdf.unsqueeze(-1).to(self.dtype)
            self.sd_val[valid_idx] += w * valid_sdf

        # Sample feature
        # print(valid_uv)
        # input()
        if self.feat_dim > 0:
            valid_feat = torch.nn.functional.grid_sample(
                feat.view(1,1,*feat.shape[-2:]).to(self.dtype),
                valid_uv.view(1,1,-1,2).to(self.dtype),
                mode='nearest',
                align_corners=False)[0,:,0].T
            ### check if non-zero label changed, if don't then lower uncertainty
            # unchanged_mask = (valid_feat == self.feat_tmp[valid_idx, -1]) & (valid_feat != 0) & (self.feat_tmp[valid_idx, -1] != 0)
            # self.uncertainty[valid_idx[unchanged_mask]] *= 0.9

            self.feat_tmp[valid_idx, -1] = valid_feat.squeeze()
            # print(valid_feat)

        # Calculate center point for each label

        unique_labels, counts = torch.unique(self.feat_tmp[:, -1], return_counts=True)
        # unique_labels, counts = torch.unique(valid_feat.squeeze(), return_counts=True)
        sorted_indices = torch.argsort(counts, descending=True)
        unique_labels = unique_labels[sorted_indices]
        # time_start = time.time()
        # if 0 not in unique_labels:
        #     unique_labels = torch.cat([torch.tensor([0], device=unique_labels.device, dtype=unique_labels.dtype), unique_labels])
        # time_end = time.time()
        # print(f"Time taken for unique labels: {time_end - time_start:.4f} seconds")
        # print(unique_labels)
        # input()

        # input()
        for label in unique_labels:
            if label == 0:
                if label.item() not in self.groups.objects:
                    self.groups.add_object(
                        object_id=label.item(),
                        center=torch.Tensor([0,0,0]).half().cuda(),
                        radius=self.bandwidth,
                        features=[],
                        w=1,
                        max_area=0
                    )
                continue  # Skip background
            label_area = (feat == label).sum()
            # print(label_area)
            label_mask = (self.feat_tmp[:, -1] == label)
            label_points = self.feat_tmp[label_mask, :3]
            # w_now = w[label_mask]
            # print(label)
            # print(label_points.shape)
            # input()
            center_point = label_points.mean(dim=0)
            label_cnt = (valid_feat == label).sum()
            # print(label_cnt)
            # label_cnt = label_points.shape[0]
            if label_cnt <= 50:
                continue
            # print(label_cnt)

            # label_cnt = 1


            # Check if object ID already exists
            if label.item() not in self.groups.objects:
                beta_obj = 0
                self.groups.add_object(
                    object_id=label.item(),
                    center=center_point,
                    radius=self.bandwidth,
                    features=[],
                    w=label_cnt,
                    max_area=label_area
                )
            else: # Update center point
                # center_shift = torch.tensor(center_point) - torch.tensor(self.groups.objects[label.item()]['center'])
                beta_obj = 0.95**(label_cnt/(self.groups.objects[label.item()]['w'] + label_cnt))
                # beta_obj = 0.95
                # print(beta_obj)
                center_new = beta_obj * self.groups.objects[label.item()]['center'] + (1-beta_obj)*center_point
                # center_new  = self.groups.objects[label.item()]['center']*(self.groups.objects[label.item()]['w']/(self.groups.objects[label.item()]['w'] + label_cnt)) + (center_point)*(label_cnt/(self.groups.objects[label.item()]['w'] + label_cnt))
                # print(center_new)
                # center_new = center_point
                update_weight = 1/(self.groups.objects[label.item()]['views']+1)
                self.groups.update_object(
                    object_id=label.item(),
                    center= center_new,
                    w = self.groups.objects[label.item()]['w']*(1-update_weight) + label_cnt*update_weight,
                    max_area=max(label_area, self.groups.objects[label.item()]['max_area'])
                )
                # print("not new")

            # Calculate distance of each point to the center
            beta_g = 0.95**(label_cnt/(self.weight[label_mask] + label_cnt))
            # beta_g = beta_obj
            # beta_g = 1-(label_cnt/(self.weight[label_mask] + label_cnt))
            # beta_g = 0.95
            # print(beta_g)

            distances = (label_points - torch.tensor(self.groups.objects[label.item()]['center'], device=label_points.device)).to(self.dtype)
            # print(self.groups.objects[label.item()]['center']-center_point)
            # input()
            # distances = (label_points - torch.tensor(center_point, device=label_points.device)).to(self.dtype)
            # print(self.groups.objects[label.item()]['center'])
            already_observed = self.observed_views[label_mask].nonzero(as_tuple=True)
            # print(self.observed_views[label_mask])
            # print(first_observed)
            # self.feat_tmp[label_mask,:self.feat_dim] = distances*self.dis_w_tmp[label_mask]
            self.feat_tmp[label_mask,:self.feat_dim] = distances
            if len(already_observed[0]) > 0:
                self.feat_tmp[label_mask,:self.feat_dim][already_observed] = ((self.feat[label_mask,:self.feat_dim]) * beta_g + distances * (1 - beta_g))[already_observed]
            self.feat[label_mask,:self.feat_dim] = self.feat_tmp[label_mask,:self.feat_dim]
            # self.feat[label_mask,:self.feat_dim] += distances * self.dis_w_tmp[label_mask]
            # self.feat[label_mask] = distances

            # self.feat[label_mask] = (self.feat[label_mask])*(self.weight[label_mask]/ (self.weight[label_mask] + label_cnt)) + distances * ((label_cnt)/ (self.weight[label_mask] + label_cnt)) 
            # self.feat[label_mask] = distances.to(self.dtype)

            
            # print(distances)
            # input()
        

            # Integrate weight
            g_weight = 1/(self.observed_views[label_mask] + 1)
            self.weight[label_mask] = self.weight[label_mask]*(1-g_weight) + label_cnt*g_weight
            self.observed_views[label_mask] += 1
            # print(self.weight[label_mask])
            # input()
            # torch.cuda.empty_cache()
            # gc.collect()
        # self.feat[valid_idx] /=  self.weight[valid_idx]
        self.distanace_weight += self.dis_w_tmp
    
    def project(self, cam, depth, feats=None, vox_id=None, index_only=False, tolerance_margin=1.0):


        # Project grid points to image
        xyz_uv = cam.project(self.xyz)
        
        # Filter points projected outside
        filter_idx = torch.where((xyz_uv.abs() <= 1-self.crop_border).all(-1))[0]
        valid_idx = filter_idx
        valid_xyz = self.xyz[filter_idx]
        valid_uv = xyz_uv[filter_idx]
        if feats is not None:
            valid_feat = feats[filter_idx]
        if vox_id is not None:
            valid_vox_id = vox_id[filter_idx]

        # print(valid_uv)
        # input()


        
        # Compute projective sdf
        valid_frame_depth = torch.nn.functional.grid_sample(
            depth.view(1,1,*depth.shape[-2:]),
            valid_uv.view(1,1,-1,2),
            mode='bilinear',
            align_corners=False).flatten()
        valid_xyz_depth = (valid_xyz - cam.position) @ cam.lookat
        valid_sdf = valid_frame_depth - valid_xyz_depth
        # print(valid_sdf.max())
        # print(valid_sdf.min())
        # print(valid_sdf)

        # input()
        
        if self.use_trunc != None:
            # Filter occluded
            if self.vox_sizes is not None:
                filter_idx = torch.where(valid_sdf.abs() <= tolerance_margin*self.vox_sizes[filter_idx])[0]
            else:
                filter_idx = torch.where(valid_sdf.abs() <= 10*self.bandwidth)[0]
            # filter_idx = torch.where(valid_sdf.abs() <= 50*self.bandwidth)[0]

            # Convert normalized uv coords back to pixel positions and filter out occluded duplicates
            width = depth.shape[-1]
            height = depth.shape[-2]
            pixel_coords = ((valid_uv + 1) / 2) * torch.tensor([width, height], device=depth.device, dtype=valid_uv.dtype)
            pixel_coords = pixel_coords.round().long()

            # Compute depth (distance along camera’s view direction) for each voxel point
            points_depth = ((valid_xyz - cam.position) @ cam.lookat).squeeze()  # shape: (N,)
            
            # Map each pixel position to a linear index
            linear_idx = pixel_coords[:, 1] * width + pixel_coords[:, 0]

            # For each pixel, determine the minimum depth (i.e. the front-most voxel)
            unique_pixels, inv_indices = torch.unique(linear_idx, return_inverse=True)
            min_depth = torch.empty(unique_pixels.shape[0], device=depth.device, dtype=points_depth.dtype)
            # Parallel computation of minimum depth per unique pixel using scatter_reduce_
            min_depth = torch.full((unique_pixels.shape[0],), float('inf'), device=points_depth.device, dtype=points_depth.dtype)
            min_depth.scatter_reduce_(0, inv_indices, points_depth, reduce="amin", include_self=True)
            depth_distance = (points_depth - min_depth[inv_indices]).abs()
            # Create a mask that keeps only those points that are nearest to the camera per pixel
            # occlusion_mask = (points_depth - min_depth[inv_indices]).abs() < 1e-6
            occlusion_mask = (depth_distance)[filter_idx] < tolerance_margin*self.vox_sizes[filter_idx]

            # Filter out occluded points
            # filter_idx = filter_idx[occlusion_mask[filter_idx]]
            filter_idx = filter_idx[occlusion_mask]

            valid_idx = valid_idx[filter_idx]
            valid_uv = valid_uv[filter_idx]
            valid_frame_depth = valid_frame_depth[filter_idx]
            valid_sdf = valid_sdf[filter_idx]
            if feats is not None:
                valid_feat = valid_feat[filter_idx]

            if vox_id is not None:
                valid_vox_id = valid_vox_id[filter_idx]

        # Create a zero value image with the same dimensions as the input depth image in RGB mode
        # out_image = torch.zeros((*depth.shape[-2:], 3), dtype=feats.dtype, device=depth.device)

        # Project the valid features onto the zero image
        # transform valid_uv from [-1, 1] into the image coordinate system
        # print(valid_uv)
        valid_uv = (valid_uv + 1) / 2 * torch.tensor([depth.shape[-1], depth.shape[-2]], device=depth.device).view(1, 2)
        # out_image[valid_uv[:, 1].long(), valid_uv[:, 0].long()] = valid_feat
        # print(valid_uv)
        # print(valid_feat)
        # print(out_image)
        # input()
        if vox_id is not None:
            if index_only==True:
                return valid_idx, valid_vox_id
            else:
                return valid_uv.round(), valid_vox_id


    
    @property
    def feature(self):
        return self.feat
        # return self.feat / self.distanace_weight

    @property
    def tsdf(self):
        return self.sd_val / self.weight

    class Groups:
        def __init__(self):
            self.objects = {}

        def add_object(self, object_id: int, center, radius: float, features: list[list[float]], w:int, max_area:int):
            """
            Add a new semantic object.

            Args:
                object_id (int): The ID of the object.
                center (float tensor): The 3D center of the object (x, y, z).
                radius (float): The effective radius of the object.
                features (list): A list of features, possibly high-dimensional features or texts.
            """
            self.objects[object_id] = {
                'center': center,
                'radius': radius,
                'features': features,
                'w':w,
                'views': 1,
                'max_area':0
            }

        def update_object(self, object_id: int, center: tuple[float, float, float] = None, radius: float = None, features: list[list[float]] = None, w=int, max_area=None):
            """
            Update an existing semantic object.

            Args:
                object_id (int): The ID of the object.
                center (tuple, optional): The new 3D center of the object (x, y, z).
                radius (float, optional): The new effective radius of the object.
                features (list, optional): The new list of high-dimensional features (each with dim=768).
            """
            if object_id in self.objects:
                if center is not None:
                    self.objects[object_id]['center'] = center
                if radius is not None:
                    self.objects[object_id]['radius'] = radius
                if features is not None:
                    self.objects[object_id]['features'] = features
                if max_area is not None:
                    self.objects[object_id]['max_area'] = max_area
                self.objects[object_id]['views'] = self.objects[object_id]['views'] + 1 

        def get_object(self, object_id: int) -> dict:
            """
            Retrieve a semantic object.

            Args:
                object_id (int): The ID of the object.

            Returns:
                dict: The semantic object with its properties.
            """
            return self.objects.get(object_id, None)

        def delete_object(self, object_id: int):
            """
            Delete a semantic object.

            Args:
                object_id (int): The ID of the object.
            """
            if object_id in self.objects.keys():
                del self.objects[object_id]