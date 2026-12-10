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
import torch
import svraster_cuda

from src.utils.image_utils import resize_rendering

class SVRenderer:

    def freeze_vox_geo(self):
        '''
        Freeze grid points parameter and pre-gather them to each voxel.
        '''
        with torch.no_grad():
            self.frozen_vox_geo = svraster_cuda.renderer.GatherGeoParams.apply(
                self.vox_geo_mode,
                self.vox_key,
                self.vox_size_inv,
                torch.arange(self.num_voxels, device="cuda"),
                self._geo_grid_pts
            )
        self._geo_grid_pts.requires_grad = False

    def unfreeze_vox_geo(self):
        '''
        Unfreeze grid points parameter.
        '''
        del self.frozen_vox_geo
        self._geo_grid_pts.requires_grad = True

    def vox_fn(self, idx, cam_pos, color_mode=None, viewdir=None):
        '''
        Per-frame voxel property processing. Two important operations:
        1. Gather grid points parameter into each voxel.
        2. Compute view-dependent color of each voxel.

        Input:
            @idx        Indices for active voxel for current frame.
            @cam_pos    Camera position.
        Output:
            @vox_params A dictionary of the pre-process voxel properties.
        '''

        if hasattr(self, 'frozen_vox_geo'):
            geos = self.frozen_vox_geo
        else:
            geos = svraster_cuda.renderer.GatherGeoParams.apply(
                self.vox_geo_mode,
                self.vox_key,
                self.vox_size_inv,
                idx,
                self._geo_grid_pts
            )

        use_external = torch.is_tensor(color_mode)

        if color_mode is None or color_mode == "sh":
            active_sh_degree = self.active_sh_degree
            color_mode = "sh"
        elif not use_external and color_mode.startswith("sh"):
            active_sh_degree = int(color_mode[2])
            color_mode = "sh"

        if use_external:
            rgbs = color_mode
        elif color_mode == "sh":
            rgbs = svraster_cuda.renderer.SH_eval.apply(
                active_sh_degree,
                idx,
                self.vox_center,
                cam_pos,
                viewdir, # Ignore above two when viewdir is not None
                self.sh0,
                self.shs,
            )
        elif color_mode == "rand":
            rgbs = torch.rand([self.num_voxels, 3], dtype=torch.float32, device="cuda")
        elif color_mode == "level":
            import matplotlib.pyplot as plt
            n_lv = float(self.octlevel.max() - self.octlevel.min())
            lv = (self.octlevel - self.octlevel.min()).div(n_lv).clamp_max(1).flatten().cpu().numpy()
            rgbs = torch.tensor(plt.get_cmap('brg')(lv)[:, :3], dtype=torch.float32, device="cuda")
        elif color_mode == "dontcare":
            rgbs = torch.empty([self.num_voxels, 3], dtype=torch.float32, device="cuda")
        else:
            raise NotImplementedError

        vox_params = {
            'geos': geos,
            'rgbs': rgbs,
            'subdiv_p': self._subdiv_p,  # Dummy param to record gradients
        }
        return vox_params

    def render(
            self,
            camera,
            color_mode=None,
            track_max_w=False,
            ss=None,
            output_depth=False,
            output_normal=False,
            output_T=False,
            rand_bg=False,
            use_auto_exposure=False,
            **other_opt):

        if os.environ.get("OPENVOXEL_CUDA_SYNC", "0") == "1":
            other_opt.setdefault("debug", True)

        ###################################
        # Pre-processing
        ###################################
        if ss is None:
            ss = self.ss
        w_src, h_src = camera.image_width, camera.image_height
        w, h = round(w_src * ss), round(h_src * ss)
        w_ss, h_ss = w / w_src, h / h_src
        if ss != 1.0 and 'gt_color' in other_opt:
            other_opt['gt_color'] = resize_rendering(other_opt['gt_color'], size=(h, w))

        ###################################
        # Call low-level rasterization API
        ###################################
        raster_settings = svraster_cuda.renderer.RasterSettings(
            color_mode=color_mode,
            vox_geo_mode=self.vox_geo_mode,
            density_mode=self.density_mode,
            image_width=w,
            image_height=h,
            tanfovx=camera.tanfovx,
            tanfovy=camera.tanfovy,
            cx=camera.cx * w_ss,
            cy=camera.cy * h_ss,
            w2c_matrix=camera.w2c,
            c2w_matrix=camera.c2w,
            background=self.bg_color,
            cam_mode=camera.cam_mode,
            near=camera.near,
            need_depth=output_depth,
            need_normal=output_normal,
            track_max_w=track_max_w,
            **other_opt)
        color, depth, normal, T, max_w, feat, hit_vox_id = svraster_cuda.renderer.rasterize_voxels(
            raster_settings,
            self.octpath,
            self.vox_center,
            self.vox_size,
            self.vox_fn)

        ###################################
        # Post-processing and pack output
        ###################################
        if rand_bg:
            color = color + T * torch.rand_like(color, requires_grad=False)
        elif not self.white_background and not self.black_background:
            color = color + T * color.mean((1,2), keepdim=True)

        if use_auto_exposure:
            color = camera.auto_exposure_apply(color)

        render_pkg = {
            'color': color,
            'depth': depth if output_depth else None,
            'normal': normal if output_normal else None,
            'T': T if output_T else None,
            'max_w': max_w,
            'feat': feat if feat.numel() > 0 else None,
            'hit_vox_id': hit_vox_id,
        }

        for k in ['color', 'depth', 'normal', 'T', 'feat']:
            render_pkg[f'raw_{k}'] = render_pkg[k]

            # Post process super-sampling
            if render_pkg[k] is not None and render_pkg[k].shape[-2:] != (h_src, w_src):
                render_pkg[k] = resize_rendering(render_pkg[k], size=(h_src, w_src))

        # Clip intensity only if we are rendering the rgb
        if not torch.is_tensor(color_mode):
            render_pkg['color'] = render_pkg['color'].clamp(0, 1)

        return render_pkg

    @torch.no_grad()
    def lift_image(self, feat, feat_w, camera, **other_opt):

        assert len(feat.shape) == 3 and feat.shape[0] == 3

        H, W = feat.shape[-2:]
        n_samp_per_vox = other_opt.get('n_samp_per_vox', 3)
        debug = other_opt.get('debug', False)

        # Preprocess octree
        n_duplicates, geomBuffer = svraster_cuda._C.rasterize_preprocess(
            W,
            H,
            camera.tanfovx,
            camera.tanfovy,
            camera.cx_p * W,
            camera.cy_p * H,
            camera.w2c,
            camera.c2w,
            svraster_cuda.meta.CamModes[camera.cam_mode],
            camera.near,

            self.octpath,
            self.vox_center,
            self.vox_size,

            debug,
        )
        in_frusts_idx = torch.where(n_duplicates > 0)[0]

        if hasattr(self, 'frozen_vox_geo'):
            geos = self.frozen_vox_geo
        else:
            geos = svraster_cuda.renderer.GatherGeoParams.apply(
                self.vox_geo_mode,
                self.vox_key,
                self.vox_size_inv,
                torch.arange(self.num_voxels, device="cuda"),
                self._geo_grid_pts
            )

        rgbs = torch.empty([self.num_voxels, 3], device="cuda")

        _, binningBuffer, imgBuffer, _, _, _, out_T, max_w, out_feat, hit_vox_id = svraster_cuda._C.rasterize_voxels(
            svraster_cuda.meta.VoxGeoModes[self.vox_geo_mode],
            svraster_cuda.meta.DensityModes[self.density_mode],
            W,
            H,
            camera.tanfovx,
            camera.tanfovy,
            camera.cx_p * W,
            camera.cy_p * H,
            camera.w2c,
            camera.c2w,
            self.bg_color,
            svraster_cuda.meta.CamModes[camera.cam_mode],
            False,
            False,
            False,
            False,

            self.octpath,
            self.vox_center,
            self.vox_size,
            geos,
            rgbs,
            torch.empty([0, 0]),

            geomBuffer,

            debug,
        )

        weight_color = svraster_cuda._C.lift_image(
            n_samp_per_vox,
            camera.tanfovx,
            camera.tanfovy,
            camera.cx_p * W,
            camera.cy_p * H,
            camera.w2c,
            camera.c2w,
            feat / (1 - out_T).clamp_min(1e-4),
            feat_w,

            self.octpath,
            self.vox_center,
            self.vox_size,
            geos,

            geomBuffer,
            binningBuffer,
            imgBuffer,

            debug)

        weight, weighted_color = weight_color.split([1, 3], dim=1)
        return weight, weighted_color
