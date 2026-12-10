# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.
#
# Portions of this file are derived from pytorch-ssim:
# Copyright (c) 2017 Evan Su
# Licensed under the MIT License. See LICENSES/MIT.txt.

import torch
import numpy as np
import torch.nn.functional as F
from random import randint

from lpips import LPIPS
from pytorch_msssim import SSIM
from fused_ssim import fused_ssim


metric_networks = {}


def l1_loss(x, y):
    return torch.nn.functional.l1_loss(x, y)

def l2_loss(x, y):
    return torch.nn.functional.mse_loss(x, y)

def huber_loss(x, y, thres=0.01):
    l1 = (x - y).abs().mean(0)
    l2 = (x - y).pow(2).mean(0)
    loss = torch.where(
        l1 < thres,
        l2,
        2 * thres * l1 - thres ** 2)
    return loss.mean()

def cauchy_loss(x, y, reduction='mean'):
    loss_map = torch.log1p(torch.square(x - y))
    if reduction == 'sum':
        return loss_map.sum()
    if reduction == 'mean':
        return loss_map.mean()
    raise NotImplementedError

def psnr_score(x, y):
    return -10 * torch.log10(l2_loss(x, y))

def ssim_score(x, y):
    if 'SSIM' not in metric_networks:
        metric_networks['SSIM'] = SSIM(data_range=1, win_size=11, win_sigma=1.5, channel=3).cuda()
    if len(x.shape) == 3:
        x = x.unsqueeze(0)
    if len(y.shape) == 3:
        y = y.unsqueeze(0)
    return metric_networks['SSIM'](x, y)

def ssim_loss(x, y):
    return 1 - ssim_score(x, y)

def fast_ssim_loss(x, y):
    # Note! Only x get gradient in backward.
    is_train = x.requires_grad or y.requires_grad
    return 1 - fused_ssim(x.unsqueeze(0), y.unsqueeze(0), padding="valid", train=is_train)

def lpips_loss(x, y, net='vgg'):
    key = f'LPIPS_{net}'
    if key not in metric_networks:
        metric_networks[key] = LPIPS(net=net, version='0.1').cuda()
    if len(x.shape) == 3:
        x = x.unsqueeze(0)
    if len(y.shape) == 3:
        y = y.unsqueeze(0)
    return metric_networks[key](x, y)

def correct_lpips_loss(x, y, net='vgg'):
    key = f'LPIPS_{net}'
    if key not in metric_networks:
        metric_networks[key] = LPIPS(net=net, version='0.1').cuda()
    if len(x.shape) == 3:
        x = x.unsqueeze(0)
    if len(y.shape) == 3:
        y = y.unsqueeze(0)
    return metric_networks[key](x*2-1, y*2-1)

def entropy_loss(prob):
    pos_prob = prob.clamp(1e-6, 1-1e-6)
    neg_prob = 1 - pos_prob
    return -(pos_prob * pos_prob.log() + neg_prob * neg_prob.log()).mean()

def prob_concen_loss(prob):
    return (prob.square() * (1 - prob).square()).mean()


def exp_anneal(end_mul, iter_now, iter_from, iter_end):
    if end_mul == 1 or iter_now >= iter_end:
        return 1
    total_len = iter_end - iter_from + 1
    now_len = max(0, iter_now - iter_from + 1)
    now_p = min(1.0, now_len / total_len)
    return end_mul ** now_p


class SparseDepthLoss:
    def __init__(self, iter_end):
        self.iter_end = iter_end

    def is_active(self, iteration):
        return iteration <= self.iter_end

    def __call__(self, cam, render_pkg):
        assert "raw_T" in render_pkg, "Forgot to set `output_depth=True` when calling render?"
        assert "raw_depth" in render_pkg, "Forgot to set `output_depth=True` when calling render?"
        assert hasattr(cam, "sparse_pt") and cam.sparse_pt is not None, "No sparse points depth?"
        depth = render_pkg['raw_depth'][0] / (1 - render_pkg['raw_T']).clamp_min_(1e-4)
        if cam.depth is not None:
            sparse_depth = cam.depth.cuda()
            # resize to match depth spatial size
            if sparse_depth.shape[-2:] != depth.shape[-2:]:
                sd = sparse_depth
                while sd.dim() < 4:
                    sd = sd.unsqueeze(0)
                sd = torch.nn.functional.interpolate(sd.float(), size=depth.shape[-2:], mode='bilinear')
                sparse_depth = sd.squeeze().to(dtype=depth.dtype)
            depth = depth.squeeze()
            sparse_depth = sparse_depth.squeeze()
            depth_mask = (sparse_depth != 0).int()
            # print(sparse_depth)
            # print(depth_mask)
            # print(depth_mask.sum())
            # input()
            depth = depth * depth_mask
            sparse_depth = sparse_depth * depth_mask
            return torch.nn.functional.smooth_l1_loss(depth, sparse_depth)
        else:
            sparse_pt = cam.sparse_pt.cuda()
            sparse_uv, sparse_depth = cam.project(sparse_pt, return_depth=True)
            rend_sparse_depth = torch.nn.functional.grid_sample(
                depth[None],
                sparse_uv[None,None],
                mode='bilinear', align_corners=False).squeeze()
            sparse_depth = sparse_depth.squeeze(1)
            return torch.nn.functional.smooth_l1_loss(rend_sparse_depth, sparse_depth)


class DepthAnythingv2Loss:
    def __init__(self, iter_from, iter_end, end_mult):
        self.iter_from = iter_from
        self.iter_end = iter_end
        self.end_mult = end_mult

    def is_active(self, iteration):
        return iteration >= self.iter_from and iteration <= self.iter_end

    def __call__(self, cam, render_pkg, iteration):
        assert hasattr(cam, "depthanythingv2"), "Estimated depth not loaded"
        assert "raw_T" in render_pkg, "Forgot to set `output_depth=True` when calling render?"
        assert "raw_depth" in render_pkg, "Forgot to set `output_depth=True` when calling render?"

        if not self.is_active(iteration):
            return 0

        invdepth = 1 / render_pkg['raw_depth'].unsqueeze(1).clamp_min(cam.near)
        alpha = (1 - render_pkg['raw_T'][None])
        mono = cam.depthanythingv2.cuda()
        mono = mono[None,None]

        if invdepth.shape[-2:] != mono.shape[-2:]:
            mono = torch.nn.functional.interpolate(
                mono, size=invdepth.shape[-2:], mode='bilinear')

        X, _, Xref = invdepth.split(1)
        X = X * alpha
        Y = mono

        with torch.no_grad():
            Ymed = Y.median()
            Ys = (Y - Ymed).abs().mean()
            Xmed = Xref.median()
            Xs = (Xref - Xmed).abs().mean()
            target = (Y - Ymed) * (Xs/Ys) + Xmed

        mask = (target > 0.01) & (alpha > 0.5)
        X = X * mask
        target = target * mask
        loss = l2_loss(X, target)

        ratio = (iteration - self.iter_from) / (self.iter_end - self.iter_from)
        mult = self.end_mult ** ratio
        return mult * loss


# Patch-normalized depth-loss lineage: DNGaussian -> GeoSVR -> OpenVoxel.
# See ATTRIBUTIONS.md for function mapping and inspected revisions.
# The following upstream notice applies to this helper lineage. Its LICENSE.md
# reference is reproduced verbatim and refers to the upstream license copied to
# LICENSES/DNGAUSSIAN-LICENSE.md, not OpenVoxel's root LICENSE.
#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#


def _normalize_patch(values, std=None):
    mean = values.mean(dim=1, keepdim=True)
    if std is None:
        std = values.std(dim=1, keepdim=True)
    floor = 1e-2 * values.reshape(-1).std().clamp_min(1e-5)
    return (values - mean) / (std + floor)


def _patchify(values, patch_size):
    return F.unfold(values, kernel_size=patch_size, stride=patch_size).transpose(1, 2).reshape(-1, patch_size**2)


def _weighted_margin_mse(prediction, target, margin=0.0, weight=None):
    residual = prediction - target
    mask = residual.abs() > margin
    if not mask.any():
        return residual.sum() * 0.0
    squared = residual.square()
    if weight is not None:
        squared = squared * weight
    return squared[mask].mean()


def _patch_normalized_mse(prediction, target, patch_size, global_std=False, weight=None):
    if patch_size is None:
        prediction_patches = prediction.reshape(prediction.shape[0], -1)
        target_patches = target.reshape(target.shape[0], -1)
        weight_patches = (
            weight.reshape(prediction.shape[0], -1)
            if weight is not None else None
        )
    else:
        prediction_patches = _patchify(prediction, patch_size)
        target_patches = _patchify(target, patch_size)
        weight_patches = _patchify(weight, patch_size) if weight is not None else None
    prediction_std = prediction.std().detach() if global_std else None
    target_std = target.std().detach() if global_std else None
    prediction_patches = _normalize_patch(prediction_patches, prediction_std)
    target_patches = _normalize_patch(target_patches, target_std)
    return _weighted_margin_mse(
        prediction_patches, target_patches, margin=1e-3, weight=weight_patches)


class DepthAnythingv2UncertaintyLoss:
    """GeoSVR-style depth loss weighted by rendered sparse-voxel level.

    Coarser voxels receive lower confidence, reducing the tendency of a noisy
    monocular prior to anchor floating geometry before adaptive subdivision
    has converged.
    """

    def __init__(
            self, iter_from, iter_end, end_mult, overall,
            power_level_uncertainty, alpha_adjust, level_from):
        self.iter_from = iter_from
        self.iter_end = iter_end
        self.end_mult = end_mult
        self.overall = overall
        self.power_level_uncertainty = power_level_uncertainty
        self.alpha_adjust = alpha_adjust
        self.level_from = level_from

    def is_active(self, iteration):
        return self.iter_from <= iteration <= self.iter_end

    def __call__(self, cam, render_pkg, iteration):
        assert hasattr(cam, "depthanythingv2"), "Estimated depth not loaded"
        assert "raw_T" in render_pkg and "raw_depth" in render_pkg
        if not self.is_active(iteration):
            return render_pkg["raw_depth"].sum() * 0.0

        depth = render_pkg["raw_depth"].clamp_min(cam.near)
        alpha = 1 - render_pkg["raw_T"]
        if self.alpha_adjust:
            depth = depth / alpha.clamp_min(1e-3).detach()

        mono = -cam.depthanythingv2.to(depth.device, non_blocking=True)[None]
        if mono.shape[-2:] != depth.shape[-2:]:
            mono = F.interpolate(
                mono[None], size=depth.shape[-2:],
                mode="bilinear", align_corners=False)[0]

        level_weight = None
        feat = render_pkg.get("feat")
        if (
            iteration >= self.level_from
            and feat is not None
            and torch.isfinite(feat).all()
        ):
            level_map = feat
            if level_map.shape[-2:] != alpha.shape[-2:]:
                level_map = F.interpolate(
                    level_map[None], size=alpha.shape[-2:],
                    mode="nearest")[0]
            level_map = (
                level_map / alpha[0].clamp_min(0.1)
            ).detach()
            if level_map.shape[-2:] != depth.shape[-2:]:
                level_map = F.interpolate(
                    level_map[None], size=depth.shape[-2:],
                    mode="nearest")[0]
            level_span = level_map.max() - level_map.min()
            if level_span > 0:
                level_weight = (
                    level_span
                    / (level_map - level_map.min()).clamp_min(1.0)
                )[None].pow(self.power_level_uncertainty)

        depth = depth[[0]]
        low_alpha = alpha < 0.8
        valid = ~low_alpha
        if not valid.any():
            return depth.sum() * 0.0
        mono = mono.clone()
        depth = depth.clone()
        mono[low_alpha] = mono[valid].mean()
        depth[low_alpha] = depth[valid].mean()

        max_patch = min(depth.shape[-2:])
        lower = min(17, max_patch)
        upper = min(31, max_patch)
        patch_size = randint(lower, upper)
        loss = _patch_normalized_mse(
            depth[None], mono[None], patch_size,
            global_std=True, weight=level_weight)
        loss = loss + 0.1 * _patch_normalized_mse(
            depth[None], mono[None], patch_size,
            global_std=False, weight=level_weight)
        if self.overall:
            loss = loss + 0.1 * _patch_normalized_mse(
                depth[None], (1 / -mono.clamp_max(-1e-4))[None],
                patch_size=None, global_std=True, weight=level_weight)

        ratio = (iteration - self.iter_from) / max(
            1, self.iter_end - self.iter_from)
        return loss * (self.end_mult ** ratio)


class DepthAnythingv3Loss:
    """Robust scale-aligned loss for pose-conditioned DA3 metric depth."""

    def __init__(
            self, iter_from, iter_end, end_mult,
            power_level_uncertainty=1.0):
        self.iter_from = iter_from
        self.iter_end = iter_end
        self.end_mult = end_mult
        self.power_level_uncertainty = power_level_uncertainty

    def is_active(self, iteration):
        return self.iter_from <= iteration <= self.iter_end

    def __call__(self, cam, render_pkg, iteration):
        assert hasattr(cam, "depthanythingv3"), "Estimated DA3 depth not loaded"
        assert "raw_T" in render_pkg and "raw_depth" in render_pkg
        if not self.is_active(iteration):
            return render_pkg["raw_depth"].sum() * 0.0

        alpha = 1 - render_pkg["raw_T"]
        depth = render_pkg["raw_depth"][[0]] / alpha.clamp_min(1e-3)
        reference = cam.depthanythingv3.to(
            depth.device, non_blocking=True)[None]
        if reference.shape[-2:] != depth.shape[-2:]:
            reference = F.interpolate(
                reference[None], size=depth.shape[-2:],
                mode="bilinear", align_corners=False)[0]

        valid = (
            (alpha > 0.5)
            & torch.isfinite(depth)
            & torch.isfinite(reference)
            & (depth > 0)
            & (reference > 0)
        )
        if not valid.any():
            return depth.sum() * 0.0

        log_depth = depth.clamp_min(1e-5).log()
        log_reference = reference.clamp_min(1e-5).log()
        # Retain DA3's relative geometry while tolerating small differences
        # between the COLMAP/SVRaster and DA3 pose scale conventions.
        log_scale = (
            log_reference[valid] - log_depth[valid]
        ).median().detach()
        residual = F.smooth_l1_loss(
            log_depth + log_scale, log_reference, reduction="none")

        weight = valid.to(residual.dtype)
        feat = render_pkg.get("feat")
        if feat is not None and torch.isfinite(feat).all():
            level = feat
            if level.shape[-2:] != alpha.shape[-2:]:
                level = F.interpolate(
                    level[None], size=alpha.shape[-2:],
                    mode="nearest")[0]
            level = (level / alpha[0].clamp_min(0.1)).detach()
            if level.shape[-2:] != depth.shape[-2:]:
                level = F.interpolate(
                    level[None], size=depth.shape[-2:],
                    mode="nearest")[0]
            span = level.max() - level.min()
            if span > 0:
                confidence = (
                    span / (level - level.min()).clamp_min(1.0)
                ).pow(self.power_level_uncertainty)
                weight = weight * confidence

        loss = (residual * weight).sum() / weight.sum().clamp_min(1)
        ratio = (iteration - self.iter_from) / max(
            1, self.iter_end - self.iter_from)
        return loss * (self.end_mult ** ratio)


def edge_aware_depth_smoothness(depth, image):
    image_grad_x = image[:, :, :, :-1] - image[:, :, :, 1:]
    image_grad_y = image[:, :, :-1, :] - image[:, :, 1:, :]
    weight_x = torch.exp(-image_grad_x.abs().mean(1, keepdim=True))
    weight_y = torch.exp(-image_grad_y.abs().mean(1, keepdim=True))
    depth_grad_x = (depth[:, :, :, :-1] - depth[:, :, :, 1:]).abs()
    depth_grad_y = (depth[:, :, :-1, :] - depth[:, :, 1:, :]).abs()
    return (
        (depth_grad_x * weight_x).sum()
        + (depth_grad_y * weight_y).sum()
    ) / (weight_x.sum() + weight_y.sum()).clamp_min(1e-6)


class Mast3rMetricDepthLoss:
    def __init__(self, iter_from, iter_end, end_mult):
        self.iter_from = iter_from
        self.iter_end = iter_end
        self.end_mult = end_mult

    def is_active(self, iteration):
        return iteration >= self.iter_from and iteration <= self.iter_end

    def __call__(self, cam, render_pkg, iteration):
        assert hasattr(cam, "mast3r_metric_depth"), "Estimated depth not loaded"
        assert "raw_T" in render_pkg, "Forgot to set `output_depth=True` when calling render?"
        assert "raw_depth" in render_pkg, "Forgot to set `output_depth=True` when calling render?"

        if not self.is_active(iteration):
            return 0

        alpha = (1 - render_pkg['raw_T'][None])
        depth = render_pkg['raw_depth'][[0]][None]
        ref = cam.mast3r_metric_depth[None,None].cuda()

        if depth.shape[-2:] != ref.shape[-2:]:
            alpha = torch.nn.functional.interpolate(
                alpha, size=ref.shape[-2:], mode='bilinear', antialias=True)
            depth = torch.nn.functional.interpolate(
                depth, size=ref.shape[-2:], mode='bilinear', antialias=True)
            # ref = torch.nn.functional.interpolate(
            #     ref, size=depth.shape[-2:], mode='bilinear')

        # Compute cauchy loss
        active_idx = torch.where(alpha > 0.5)
        depth = depth / alpha
        loss = cauchy_loss(depth[active_idx], ref[active_idx], reduction='sum')
        loss = loss * (1 / depth.numel())

        ratio = (iteration - self.iter_from) / (self.iter_end - self.iter_from)
        mult = self.end_mult ** ratio
        return mult * loss


class NormalDepthConsistencyLoss:
    def __init__(self, iter_from, iter_end, ks, tol_deg):
        self.iter_from = iter_from
        self.iter_end = iter_end
        self.ks = ks
        self.tol_cos = np.cos(np.deg2rad(tol_deg))

    def is_active(self, iteration):
        return iteration >= self.iter_from and iteration <= self.iter_end

    def __call__(self, cam, render_pkg, iteration):
        assert "raw_T" in render_pkg, "Forgot to set `output_T=True` when calling render?"
        assert "raw_depth" in render_pkg, "Forgot to set `output_depth=True` when calling render?"
        assert "raw_normal" in render_pkg, "Forgot to set `output_normal=True` when calling render?"

        if not self.is_active(iteration):
            return 0

        # Read rendering results
        render_alpha = 1 - render_pkg['raw_T'].detach().squeeze(0)
        render_depth = render_pkg['raw_depth'][0]
        render_normal = render_pkg['raw_normal']

        # Compute depth to normal
        N_mean = cam.depth2normal(render_depth, ks=self.ks, tol_cos=self.tol_cos)

        # Blend with alpha and compute target
        target = render_alpha.square()
        N_mean = N_mean * render_alpha

        # Compute loss
        mask = (N_mean != 0).any(0)
        loss_map = (target - (render_normal * N_mean).sum(dim=0)) * mask
        loss = loss_map.mean()
        return loss


class NormalMedianConsistencyLoss:
    def __init__(self, iter_from, iter_end):
        self.iter_from = iter_from
        self.iter_end = iter_end

    def is_active(self, iteration):
        return iteration >= self.iter_from and iteration <= self.iter_end

    def __call__(self, cam, render_pkg, iteration):
        assert "raw_depth" in render_pkg, "Forgot to set `output_depth=True` when calling render?"
        assert "raw_normal" in render_pkg, "Forgot to set `output_normal=True` when calling render?"

        if not self.is_active(iteration):
            return 0

        # TODO: median depth is not differentiable
        render_median = render_pkg['raw_depth'][2]
        render_normal = render_pkg['raw_normal']

        # Compute depth to normal
        N_med = cam.depth2normal(render_median, ks=3)

        # Compute loss
        mask = (N_med != 0).any(0)
        loss_map = (1 - (render_normal * N_med).sum(dim=0)) * mask
        loss = loss_map.mean()
        return loss
