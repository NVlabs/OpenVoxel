/*
 * SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: LicenseRef-NvidiaProprietary
 *
 * NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
 * property and proprietary rights in and to this material, related
 * documentation and any modifications thereto. Any use, reproduction,
 * disclosure or distribution of this material and related documentation
 * without an express license agreement from NVIDIA CORPORATION or
 * its affiliates is strictly prohibited.
 */

#include "lift_image.h"
#include "raster_state.h"
#include "auxiliary.h"

#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include <cuda.h>
#include <cuda_runtime.h>

#include <cub/cub.cuh>
#include <cub/device/device_radix_sort.cuh>

#include <cooperative_groups.h>
namespace cg = cooperative_groups;


namespace LIFT_IMAGE {

// A distinct temporary slot is owned by each (voxel, quadrant, tile).
// Slots are in the per-voxel order used by forward.cu::duplicateWithKeys.
__device__ __forceinline__ double4 sum4(double4 a, double4 b)
{
    return make_double4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

struct AddFour {
    __device__ __forceinline__ double4 operator()(double4 a, double4 b) const { return sum4(a, b); }
};

__device__ __forceinline__ uint32_t duplicate_slot(
    int id, unsigned quad, uint2 bbox, const uint32_t* scan, const uint32_t* quadrants)
{
    uint2 lo, hi;
    getBboxTileRect(bbox, lo, hi, gridDim);
    const uint32_t nx = hi.x - lo.x + 1;
    const uint32_t ny = hi.y - lo.y + 1;
    const uint32_t older_quads = __popc(quadrants[id] & ((1u << quad) - 1));
    return (id ? scan[id - 1] : 0) + older_quads * (nx * ny) +
           (blockIdx.y - lo.y) * nx + blockIdx.x - lo.x;
}

__global__ void gather_voxel_sums(int P, const uint32_t* scan,
                                  const double4* parts, float4* out)
{
    const int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= P) return;
    double4 s = make_double4(0., 0., 0., 0.);
    for (uint32_t i = id ? scan[id - 1] : 0; i < scan[id]; ++i)
        s = sum4(s, parts[i]);
    out[id] = make_float4((float)s.x, (float)s.y, (float)s.z, (float)s.w);
}


__global__ void __launch_bounds__(BLOCK_X * BLOCK_Y)
liftCUDA(
    const uint2* __restrict__ ranges,
    const uint32_t* __restrict__ vox_list,
    int W, int H, int P,
    const float tan_fovx, const float tan_fovy,
    const float cx, const float cy,
    const float* __restrict__ c2w_matrix,
    const float* __restrict__ feat,
    const float* __restrict__ feat_w,

    const int n_samp,
    const uint2* __restrict__ bboxes,
    const float3* __restrict__ vox_centers,
    const float* __restrict__ vox_lengths,
    const float* __restrict__ geos,

    uint32_t* __restrict__ tile_last,
    uint32_t* __restrict__ n_contrib,

    const uint32_t* __restrict__ scan,
    const uint32_t* __restrict__ quadrants,
    double4* __restrict__ parts)
{
    // Identify current tile and associated min/max pixel range.
    auto block = cg::this_thread_block();
    uint32_t horizontal_blocks = (W + BLOCK_X - 1) / BLOCK_X;
    int thread_id = block.thread_rank();
    int tile_id = block.group_index().y * horizontal_blocks + block.group_index().x;
    uint2 pix_min = { block.group_index().x * BLOCK_X, block.group_index().y * BLOCK_Y };
    uint2 pix_max = { min(pix_min.x + BLOCK_X, W), min(pix_min.y + BLOCK_Y , H) };

    uint2 pix;
    uint32_t pix_id;
    float2 pixf;
    if (BLOCK_X % 8 == 0 && BLOCK_Y % 4 == 0)
    {
        // Pack the warp threads into a 4x8 macro blocks.
        // It could reduce idle warp threads as the voxels to render
        // are more coherent in 4x8 than 2x16 rectangle.
        int macro_x_num = BLOCK_X / 8;
        int macro_id = thread_id / 32;
        int macro_xid = macro_id % macro_x_num;
        int macro_yid = macro_id / macro_x_num;
        int micro_id = thread_id % 32;
        int micro_xid = micro_id % 8;
        int micro_yid = micro_id / 8;
        pix = { pix_min.x + macro_xid * 8 + micro_xid, pix_min.y + macro_yid * 4 + micro_yid};
        pix_id = W * pix.y + pix.x;
        pixf = { (float)pix.x, (float)pix.y };
    }
    else
    {
        pix = { pix_min.x + block.thread_index().x, pix_min.y + block.thread_index().y };
        pix_id = W * pix.y + pix.x;
        pixf = { (float)pix.x, (float)pix.y };
    }

    // Compute camera info.
    float3 ro, rd, rd_inv;
    float rd_norm_inv;
    const float3 cam_rd = compute_ray_d(pixf, W, H, tan_fovx, tan_fovy, cx, cy);
    const float rd_norm = sqrtf(dot(cam_rd, cam_rd));
    const float3 rd_raw = rotate_3x4(c2w_matrix, cam_rd);
    rd_norm_inv = 1.f / rd_norm;
    ro = last_col_3x4(c2w_matrix);
    rd = rd_raw * rd_norm_inv;
    rd_inv = {1.f/ rd.x, 1.f / rd.y, 1.f / rd.z};

    const uint32_t pix_quad_id = compute_ray_quadrant_id(rd);

    // Check if this thread is associated with a valid pixel or outside.
    bool inside = (pix.x < W) && (pix.y < H);

    // Load start/end range of IDs to process in BinningState.
    uint2 range = ranges[tile_id];
    const int rounds = ((range.y - range.x + BLOCK_SIZE - 1) / BLOCK_SIZE);

    // Init the last non-occluded range index of the tile.
    if (thread_id == 0)
        tile_last[tile_id] = range.x;

    // Allocate storage for batches of collectively fetched data.
    // 3090Ti shared memory per-block statistic:
    //   total shared memory      = 49152 bytes
    //   shared memory per-thread = 49152/BLOCK_SIZE = 192 bytes
    //                            = 48 int or float
    __shared__ int collected_vox_id[BLOCK_SIZE];
    __shared__ int collected_quad_id[BLOCK_SIZE];
    __shared__ uint2 collected_bbox[BLOCK_SIZE];
    __shared__ float3 collected_vox_c[BLOCK_SIZE];
    __shared__ float collected_vox_l[BLOCK_SIZE];
    __shared__ float collected_geo_params[BLOCK_SIZE * 8];

    using Reduce = cub::BlockReduce<double4, BLOCK_X, cub::BLOCK_REDUCE_WARP_REDUCTIONS, BLOCK_Y>;
    __shared__ Reduce::TempStorage reduce_storage;

    // Load the pixel to lift
    float rgb[3];
    float rgb_w;
    if (inside)
    {
        rgb[0] = feat[0 * H * W + pix_id];
        rgb[1] = feat[1 * H * W + pix_id];
        rgb[2] = feat[2 * H * W + pix_id];
        rgb_w = feat_w[pix_id];
    }

    // Initialize helper variables.
    float T = 1.f;
    bool done = (!inside) || (rgb_w < 1e-6f);
    int toDo = range.y - range.x;

    for (int i = 0; i < rounds; i++, toDo -= BLOCK_SIZE)
    {
        // End if entire block votes that it is done rasterizing.
        int num_done = __syncthreads_count(done);
        if (num_done == BLOCK_SIZE)
            break;

        // Collectively fetch batch of voxel data from global to shared.
        int progress = i * BLOCK_SIZE + thread_id;
        if (range.x + progress < range.y)
        {
            uint32_t order_val = vox_list[range.x + progress];
            uint32_t vox_id = decode_order_val_4_vox_id(order_val);
            uint32_t quad_id = decode_order_val_4_quadrant_id(order_val);
            if (vox_id >= P)
            {
                collected_vox_id[thread_id] = -1;
            }
            else
            {
                collected_vox_id[thread_id] = vox_id;
                collected_quad_id[thread_id] = quad_id;
                collected_bbox[thread_id] = bboxes[vox_id];
                collected_vox_c[thread_id] = vox_centers[vox_id];
                collected_vox_l[thread_id] = vox_lengths[vox_id];
                for (int k=0; k<8; ++k)
                    collected_geo_params[thread_id*8 + k] = geos[vox_id*8 + k];
            }
        }
        block.sync();

        // Iterate over the current batch directly.  The previous
        // implementation first stored matching shared-memory indices in a
        // per-thread int[BLOCK_SIZE] and then traversed them again.  At a
        // 256-thread block size that spills roughly 256 KiB of thread-local
        // arrays per block and, in long fusion runs, produced corrupted
        // indices and out-of-bounds atomics.  A single pass is equivalent and
        // keeps the validated voxel id in a register through accumulation.
        const int end_j = min(BLOCK_SIZE, toDo);
        for (int j = 0; j < end_j; ++j)
        {
            double4 vote = make_double4(0., 0., 0., 0.);
            // Every lane reaches Reduce, including rays that have stopped or skip this voxel.
            do {
                if (done) break;
                const int vox_id = collected_vox_id[j];
                if (vox_id < 0 || vox_id >= P)
                    continue;
                // Check if the pixel in the projected bbox region.
                // Check if the quadrant id match the pixel.
                if (!pix_in_bbox(pix, collected_bbox[j]) || pix_quad_id != collected_quad_id[j])
                    continue;

                // Compute ray aabb intersection
                const float3 vox_c = collected_vox_c[j];
                const float vox_l = collected_vox_l[j];
                const float2 ab = ray_aabb(vox_c, vox_l, ro, rd_inv);
                const float a = ab.x;
                const float b = ab.y;
                if (a > b)
                    continue;  // Skip if no intersection.

                float geo_params[8];
                for (int k=0; k<8; ++k)
                    geo_params[k] = collected_geo_params[j*8 + k];

                // Compute volume density
                float vol_int = 0.f;
                float interp_w[8];

                // Quadrature integral from trilinear sampling.
                float vox_l_inv = 1.f / vox_l;
                const float n_samp_inv = 1.f / static_cast<float>(n_samp);
                const float step_sz = (b - a) * n_samp_inv;
                const float3 step = step_sz * rd;
                float3 pt = ro + (a + 0.5f * step_sz) * rd;
                float3 qt = (pt - (vox_c - 0.5f * vox_l)) * vox_l_inv;
                const float3 qt_step = step * vox_l_inv;

                #pragma unroll
                for (int k=0; k<n_samp; k++, qt=qt+qt_step)
                {
                    tri_interp_weight(qt, interp_w);
                    float d = 0.f;
                    for (int iii=0; iii<8; ++iii)
                        d += geo_params[iii] * interp_w[iii];

                    const float local_vol_int = STEP_SZ_SCALE * step_sz * exp_linear_11(d);
                    vol_int += local_vol_int;
                }

                // Compute alpha from volume integral.
                float alpha = min(MAX_ALPHA, 1.f - expf(-vol_int));
                if (alpha < MIN_ALPHA)
                    continue;

                // Compute weight
                float pt_w = T * alpha;

                const double w = double(rgb_w * pt_w);
                vote = make_double4(w, w * rgb[0], w * rgb[1], w * rgb[2]);
                T *= (1.f - alpha);
                done |= (T < EARLY_STOP_T);
            } while (false);
            const double4 total = Reduce(reduce_storage).Reduce(vote, AddFour{});
            const int id = collected_vox_id[j];
            if (thread_id == 0 && id >= 0)
                parts[duplicate_slot(id, collected_quad_id[j], collected_bbox[j], scan, quadrants)] = total;
            block.sync(); // Complete reads before reusing CUB and batch storage.
        }
    }
}

// Mid-level C interface for the entire rasterization procedure.
void lift_image_procedure(
    char* geom_buffer,
    char* binning_buffer,
    char* image_buffer,
    const int P,
    const int n_samp_per_vox,
    const int width, const int height,
    const float tan_fovx, const float tan_fovy,
    const float cx, float cy,
    const float* w2c_matrix,
    const float* c2w_matrix,
    const float* feat,
    const float* feat_w,

    const int64_t* octree_paths,
    const float* vox_centers,
    const float* vox_lengths,
    const float* geos,

    float* weight_color, const torch::TensorOptions& opts, cudaStream_t stream,

    bool debug)
{
    dim3 tile_grid((width + BLOCK_X - 1) / BLOCK_X, (height + BLOCK_Y - 1) / BLOCK_Y, 1);
    dim3 block(BLOCK_X, BLOCK_Y, 1);

    // Recover the preprocessing results.
    RASTER_STATE::GeometryState geomState = RASTER_STATE::GeometryState::fromChunk(geom_buffer, P);
    RASTER_STATE::ImageState imgState = RASTER_STATE::ImageState::fromChunk(image_buffer, width * height, tile_grid.x * tile_grid.y);

    // Retrieve total number of voxels after duplication.
    int num_rendered;
    C10_CUDA_CHECK(cudaMemcpyAsync(&num_rendered, geomState.n_duplicates_scan + P - 1,
                                   sizeof(num_rendered), cudaMemcpyDeviceToHost, stream));
    C10_CUDA_CHECK(cudaStreamSynchronize(stream));
    if (num_rendered == 0) return;
    TORCH_CHECK(num_rendered > 0, "invalid SVRaster duplicate count");
    // Blocks may stop before their final batch. Unvisited duplicate slots are zero.
    auto partials = torch::zeros({num_rendered, 4}, opts.dtype(torch::kFloat64));
    double4* parts = reinterpret_cast<double4*>(partials.data_ptr<double>());
    CHECK_CUDA(debug);
    RASTER_STATE::BinningState binningState = RASTER_STATE::BinningState::fromChunk(binning_buffer, num_rendered);

    // Lift image
    liftCUDA <<<tile_grid, block, 0, stream>>> (
        imgState.ranges,
        binningState.vox_list,
        width, height, P,
        tan_fovx, tan_fovy,
        cx, cy,
        c2w_matrix,
        feat,
        feat_w,

        n_samp_per_vox,
        geomState.bboxes,
        (float3*)vox_centers,
        vox_lengths,
        geos,

        imgState.tile_last,
        imgState.n_contrib,

        geomState.n_duplicates_scan, geomState.cam_quadrant_bitsets, parts);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    gather_voxel_sums<<<(P + 255) / 256, 256, 0, stream>>>(
        P, geomState.n_duplicates_scan, parts, reinterpret_cast<float4*>(weight_color));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    CHECK_CUDA(debug);
}

torch::Tensor lift_image(
    const int n_samp_per_vox,
    const float tan_fovx, const float tan_fovy,
    const float cx, const float cy,
    const torch::Tensor& w2c_matrix,
    const torch::Tensor& c2w_matrix,
    const torch::Tensor& feat,
    const torch::Tensor& feat_w,

    const torch::Tensor& octree_paths,
    const torch::Tensor& vox_centers,
    const torch::Tensor& vox_lengths,
    const torch::Tensor& geos,

    const torch::Tensor& geomBuffer,
    const torch::Tensor& binningBuffer,
    const torch::Tensor& imgBuffer,

    const bool debug)
{
    if (vox_centers.ndimension() != 2 || vox_centers.size(1) != 3)
        AT_ERROR("vox_centers must have dimensions (num_points, 3)");
    if (feat.size(0) != 3)
        AT_ERROR("feat dimension only support 3.");

    const int P = vox_centers.size(0);
    const int H = feat.size(1);
    const int W = feat.size(2);

    c10::cuda::CUDAGuard guard(vox_centers.device());
    const auto float_opts = vox_centers.options().dtype(torch::kFloat32);
    const cudaStream_t stream = c10::cuda::getCurrentCUDAStream();

    torch::Tensor weight_color = torch::full({P, 4}, 0.f, float_opts);

    if(P != 0 && W != 0 && H != 0)
        lift_image_procedure(
            reinterpret_cast<char*>(geomBuffer.contiguous().data_ptr()),
            reinterpret_cast<char*>(binningBuffer.contiguous().data_ptr()),
            reinterpret_cast<char*>(imgBuffer.contiguous().data_ptr()),
            P,
            n_samp_per_vox,

            W, H,
            tan_fovx, tan_fovy,
            cx, cy,
            w2c_matrix.contiguous().data_ptr<float>(),
            c2w_matrix.contiguous().data_ptr<float>(),
            feat.contiguous().data_ptr<float>(),
            feat_w.contiguous().data_ptr<float>(),

            octree_paths.contiguous().data_ptr<int64_t>(),
            vox_centers.contiguous().data_ptr<float>(),
            vox_lengths.contiguous().data_ptr<float>(),
            geos.contiguous().data_ptr<float>(),

            weight_color.data_ptr<float>(), float_opts, stream,

            debug);

    return weight_color;
}

}
