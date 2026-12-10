# Third-Party Notices and Attributions

This document identifies third-party material included in, modified by, or
used by OpenVoxel. It is provided for attribution; it does
not replace the applicable license text or a notice in an individual source
file.

## Source code included or modified in this repository

### SVRaster

- Upstream: <https://github.com/NVlabs/svraster>
- Copyright: NVIDIA Corporation & Affiliates
- License: NVIDIA Source Code License for SVRaster
- Local license copy: [`LICENSES/SVRASTER-LICENSE.md`](LICENSES/SVRASTER-LICENSE.md)

OpenVoxel incorporates and modifies SVRaster reconstruction code, principally
under `train.py`, `src/`, and `cuda/`. Original source-file notices are retained.
The OpenVoxel license does not remove or relax the SVRaster terms.

### GeoSVR-derived geometry regularization

- Upstream: <https://github.com/Fictionarry/GeoSVR/tree/44bf7e74471e4cbeb2a11a7f86870208a2861bd1>
- Source revision used for incorporation: `44bf7e74471e4cbeb2a11a7f86870208a2861bd1`
- Repository-level license: NVIDIA Source Code License for SVRaster
- Local license copy: [`LICENSES/SVRASTER-LICENSE.md`](LICENSES/SVRASTER-LICENSE.md)

Relative to the NVlabs/SVRaster baseline, OpenVoxel incorporates and modifies
selected GeoSVR functionality: sparse-voxel-level uncertainty weighting for
Depth Anything V2 supervision, surface rectification, and voxel scaling
penalty, together with the corresponding Python configuration/training
integration and CUDA renderer interfaces. Relevant OpenVoxel files include
`src/config.py`, `src/utils/loss_utils.py`, `train.py`,
`cuda/svraster_cuda/renderer.py`, `cuda/src/backward.h`,
`cuda/src/backward.cu`, and `cfg/geometry/geosvr_ref_lerf.yaml`.

GeoSVR is not installed, linked, cloned, or downloaded as a separate runtime
component. The revision above is the source revision used for incorporation.
The GeoSVR repository includes the NVIDIA Source Code License for SVRaster as
its repository-level license.
See the Governing Terms and Additional Information in README.md; retained
upstream notices and license copies remain applicable to the identified portions.

### DNGaussian patch-normalized depth-loss lineage (via GeoSVR)

- Upstream inspected: <https://github.com/Fictionarry/DNGaussian/tree/22a588c74db48e587294451005a05b156435b3d2>
- Comparison file: [`utils/loss_utils.py`](https://github.com/Fictionarry/DNGaussian/blob/22a588c74db48e587294451005a05b156435b3d2/utils/loss_utils.py)
- Intermediate source: GeoSVR `44bf7e74471e4cbeb2a11a7f86870208a2861bd1`, `src/utils/loss_utils.py`.
- Upstream file notice: Copyright (C) 2023, Inria; GRAPHDECO research group.
- Upstream repository license copy: [`LICENSES/DNGAUSSIAN-LICENSE.md`](LICENSES/DNGAUSSIAN-LICENSE.md), reproduced verbatim from the inspected revision.

GeoSVR's README acknowledges DNGaussian for regularization. Source comparison
identifies the patch-normalization, patch extraction, margin-MSE, and local/global
patch-normalized depth-loss lineage in GeoSVR's `normalize`, `patchify`,
`margin_l2_loss`, `patch_norm_mse_loss`, and `patch_norm_mse_loss_global`.
OpenVoxel adapts this GeoSVR path in `src/utils/loss_utils.py` through
`_normalize_patch`, `_patchify`, `_weighted_margin_mse`, and
`_patch_normalized_mse`, called by `DepthAnythingv2UncertaintyLoss`.
OpenVoxel's adaptations include numerical guards, empty-mask handling, weighted
residuals, and consolidated local/global normalization; these are not presented
as an independent implementation with no upstream lineage.

The DNGaussian revision above is the revision inspected for this provenance
comparison, not a claim that GeoSVR originally copied that exact revision.
The original upstream revision used by GeoSVR has not been established.
The upstream Inria file notice is reproduced next to the affected helper block;
its reference to `LICENSE.md` denotes the upstream license reproduced in
`LICENSES/DNGAUSSIAN-LICENSE.md`, not OpenVoxel's root `LICENSE`.
The retained upstream notices and license copies
remain applicable; see the Governing Terms and Additional Information in
README.md.

### Gaussian Splatting and differential Gaussian rasterization

- Upstream: <https://github.com/graphdeco-inria/gaussian-splatting>
- Upstream: <https://github.com/graphdeco-inria/diff-gaussian-rasterization>
- Copyright: Inria and the Max Planck Institut for Informatik
- Governing license: [Gaussian-Splatting License](https://github.com/graphdeco-inria/gaussian-splatting/blob/main/LICENSE.md)
- Local license copy: [`LICENSE_inria.md`](LICENSE_inria.md)

SVRaster identifies portions derived from these projects. OpenVoxel inherits
those portions as an integrated part of the SVRaster reconstruction stack,
principally across `train.py`, `src/`, and `cuda/`. The Inria-derived code is
interwoven with SVRaster's Python training pipeline, renderer bindings, and
CUDA implementation; it is not included as a separable runtime dependency or
standalone submodule. Physically moving it to a separate directory would
require restructuring Python imports, CUDA/C++ include and build paths, and
the inherited SVRaster implementation.

The affected files and derivative portions retain their original source-file
notices and remain subject to the Gaussian-Splatting License. The local license
copy and this file-level mapping are provided because the material cannot be
cleanly isolated into a separate directory without substantive code and build
changes.

### Segment Anything automatic mask generator

- Upstream: <https://github.com/facebookresearch/segment-anything>
- Copyright: Meta Platforms, Inc. and affiliates
- License: Apache License 2.0
- Local license copy: [`LICENSES/APACHE-2.0.txt`](LICENSES/APACHE-2.0.txt)
- OpenVoxel file: `src/automatic_mask_generator_ours.py`

The OpenVoxel file adapts the upstream automatic mask generator for the SAM 2
interfaces. The Meta notice is retained at the top of that file. OpenVoxel
modifications are additionally subject to the root OpenVoxel license.

### pytorch-ssim-derived code

- Upstream: <https://github.com/Po-Hsun-Su/pytorch-ssim>
- Copyright: Evan Su, 2017
- License: MIT License
- Local license copy: [`LICENSES/MIT.txt`](LICENSES/MIT.txt)

The SVRaster distribution identifies `src/utils/loss_utils.py` as containing
code derived from this project. See the source-file notice and the local MIT
license copy in `LICENSES/MIT.txt`.

## External components obtained at installation or runtime

The following components are referenced or downloaded by the installers and
runtime configuration. They are not relicensed by OpenVoxel and are not
redistributed in this source repository. Users must review and comply with the
versions and terms they obtain, including any model-card, acceptable-use,
dataset, or checkpoint-specific restrictions.

| Component | OpenVoxel reference | Upstream terms |
|---|---|---|
| Describe Anything Model (DAM) code | [`NVlabs/describe-anything`](https://github.com/NVlabs/describe-anything), source revision `153ad3d33c29324e9197f565547c6bc8500da02d` | Code: [Apache License 2.0](https://github.com/NVlabs/describe-anything/blob/153ad3d33c29324e9197f565547c6bc8500da02d/LICENSE). DAM model weights: NVIDIA Noncommercial License according to the model publisher. |
| DAM-3B-Video weights | [`nvidia/DAM-3B-Video`](https://huggingface.co/nvidia/DAM-3B-Video), model revision `6bcfdb647af92d7fbbedc2343f1efe661caf01ab` | [NVIDIA Noncommercial License](https://huggingface.co/nvidia/DAM-3B-Video/blob/6bcfdb647af92d7fbbedc2343f1efe661caf01ab/LICENSE); obtained separately from the model publisher. |
| Qwen3-VL-8B-Instruct | [`Qwen/Qwen3-VL-8B-Instruct`](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct), model revision `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b` | [Apache License 2.0](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/blob/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b/LICENSE) according to the model repository. |
| Segment Anything 2 | [`facebookresearch/sam2`](https://github.com/facebookresearch/sam2), source revision `2b90b9f5ceec907a1c18123530e92e794ad901a4` | Code and checkpoints: [Apache License 2.0](https://github.com/facebookresearch/sam2/blob/2b90b9f5ceec907a1c18123530e92e794ad901a4/LICENSE). The A100 and H100 installers and `requirements.txt` pin this source revision. |
| MASt3R / DUSt3R | `naver/mast3r`, source revision `f5209afc300cec36239a7ac992263f36847bbba0`; MASt3R ViT-Large checkpoint revision `06e7259f34c3060f322df5cb0c7b9094f57e41fc` | Upstream code and models use noncommercial Creative Commons terms; checkpoint use can additionally depend on licenses of training datasets. Review the selected checkpoint before distribution or use. |
| Depth Anything V2 Large | [`depth-anything/Depth-Anything-V2-Large-hf`](https://huggingface.co/depth-anything/Depth-Anything-V2-Large-hf), model revision `7581137eff8d4e94f6e796d3baea0e9fa79b22d2` | [Creative Commons Attribution-NonCommercial 4.0](https://huggingface.co/depth-anything/Depth-Anything-V2-Large-hf/blob/7581137eff8d4e94f6e796d3baea0e9fa79b22d2/LICENSE) according to the model repository. |
| BRIA RMBG-2.0 | [Official model repository](https://huggingface.co/briaai/RMBG-2.0); optional user-managed local model and custom code, enabled with `OPENVOXEL_ENABLE_RMBG=1` and `RMBG_MODEL_PATH` | Users must obtain access and review/comply with the publisher's current model, code, and noncommercial terms. OpenVoxel does not obtain or redistribute these files or install RMBG-specific dependencies. |
| Depth Anything 3 | [`ByteDance-Seed/depth-anything-3`](https://github.com/ByteDance-Seed/depth-anything-3), source revision `3fe327a6abe2e5db95b54444ea95463dbfef5610`; optional, user-obtained, local-only [`depth-anything/DA3-BASE`](https://huggingface.co/depth-anything/DA3-BASE) model revision `f4a6c9b3c95e41c82048423d3493a81ec3fa810e` | [Apache License 2.0](https://github.com/ByteDance-Seed/depth-anything-3/blob/3fe327a6abe2e5db95b54444ea95463dbfef5610/LICENSE) according to the upstream source and model repositories. |
| fused-ssim | [`rahul-goel/fused-ssim`](https://github.com/rahul-goel/fused-ssim), source revision `a7c48d6dd7ac6dc39a7958c7c4452e0b10418f38` | [MIT License](https://github.com/rahul-goel/fused-ssim/blob/a7c48d6dd7ac6dc39a7958c7c4452e0b10418f38/LICENSE). The A100 and H100 installers and `requirements.txt` pin this source revision. |
| Ref-LERF | `FudanCVL/Ref-Lerf` | Obtained separately by users through the upstream link; no OpenVoxel download script. The dataset repository declares Apache License 2.0; users must also review the underlying scene/image terms and benchmark notices. |

The full Python environment in `requirements.txt` contains additional
third-party packages installed from package indexes. Those packages are not
included in this repository and remain governed by their own upstream terms.
A dependency being installable with OpenVoxel does not mean that it is covered
by the OpenVoxel license.
