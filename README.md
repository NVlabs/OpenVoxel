# OpenVoxel

[License / Governing Terms](#governing-terms) · [Additional Information](#additional-information)

## CVPR 2026

**OpenVoxel: Training-Free Grouping and Captioning Voxels for Open-Vocabulary 3D Scene Understanding**<br>
Sheng-Yu Huang · Jaesung Choe · Yu-Chiang Frank Wang · Cheng Sun

[Paper (CVF)](https://openaccess.thecvf.com/content/CVPR2026/html/Huang_OpenVoxel_Training-Free_Grouping_and_Captioning_Voxels_for_Open-Vocabulary_3D_Scene_CVPR_2026_paper.html) · [arXiv](https://arxiv.org/abs/2601.09575) · [Project page](https://peterjohnsonhuang.github.io/openvoxel-pages/) · [Results](#results) · [Reproduce Ref-LERF](#run)

## Method

[![Figure 2 from the CVPR paper. OpenVoxel groups reconstructed voxels, describes each group from multiple views, and retrieves groups from the resulting scene map for a referring expression.](assets/openvoxel-figure-2.png)](https://arxiv.org/html/2601.09575v1#S3.F2)

**Figure 2.** OpenVoxel lifts masks from multiple views into 3D voxel groups.
It stores each group’s caption and position in a scene map, then uses that map
to select the object described by a query.

## Results

Ref-LERF has **227 queries across four scenes**. Each row averages five seeds. The
models use the same 20,000-step Fudan reconstructions with DA3, initial SAM2.1
masks and RMBG-2.0. Within each scene and seed, they share voxel groups, clips
and DAM descriptions. Each Qwen model refines the descriptions, builds its own
scene map, rewrites the queries with RGB and retrieves groups with adaptive RGB
and a 256-token budget.

| Model | Macro mIoU | Figurines | Ramen | Teatime | Waldo Kitchen |
|---|---:|---:|---:|---:|---:|
| Qwen3-VL-8B-Instruct (default) | 46.98 ± 1.65 | 44.47 | 56.13 | 53.02 | 34.31 |
| Qwen3.5-9B | 44.80 ± 1.09 | 45.98 | 44.36 | 58.27 | 30.58 |
| Qwen3.5-27B | **59.75 ± 1.03** | 56.42 | 54.70 | 76.72 | 51.14 |
| Qwen3.5-35B-A3B | 48.80 ± 2.14 | 48.11 | 55.96 | 61.48 | 29.63 |

Scores are mIoU percentages. Each scene averages its queries, including empty
predictions. Macro mIoU weights the four scenes equally and reports the mean ±
population standard deviation across five seeds. Grouping settings were tuned on
these evaluation scenes. [Five-seed reproduction commands](#five-seed-comparison)

<details>
<summary>Per-seed results, prediction counts and reproducibility</summary>

The four scenes contribute 63, 76, 59 and 29 queries per seed, respectively.
Each model uses greedy decoding and produces 1,135 predictions. DAM temperature
is 0. Qwen uses up to 512 tokens for caption refinement and 64 for query
rephrasing. RGB retrievals count the final retrieval calls that used the image.

During grouping, the SAM2 re-prompt interval was 2 for Figurines and 3 for
Ramen and Teatime. Waldo Kitchen used 500, which triggered no re-prompts across
its 38 sampled grouping views.

| Model | Macro by seed (9453 / 1234 / 502130 / 130502 / 2026) | RGB retrievals | Invalid responses | Empty masks |
|---|---|---:|---:|---:|
| Qwen3-VL-8B-Instruct | 48.78 / 47.76 / 44.88 / 45.14 / 48.36 | 34 | 23 | 91 |
| Qwen3.5-9B | 42.99 / 44.54 / 46.30 / 44.78 / 45.39 | 127 | 0 | 53 |
| Qwen3.5-27B | 60.88 / 58.46 / 60.28 / 58.56 / 60.53 | 64 | 10 | 57 |
| Qwen3.5-35B-A3B | 48.05 / 46.16 / 51.22 / 47.15 / 51.40 | 149 | 4 | 59 |

Invalid responses fail the format, group ID or caption checks. Empty masks
count every prediction with zero foreground pixels, including valid empty selections.

With the 20,000-step checkpoints and initial SAM2 masks fixed, we repeated
grouping through evaluation on another H100 node for the default 8B model.
All 20 scene–seed pairs matched, including every voxel group ID and all
1,135 predicted PNGs byte for byte. Each Qwen3.5 row uses one run per seed.
The repository does not distribute those four checkpoints or initial mask banks.
Retraining from the public RGB and cameras can produce different checkpoints and scores.

</details>

<details>
<summary>Paper reference and earlier single-seed retrieval ablations</summary>

The release controls below used an earlier grouping configuration, 415 DAM
descriptions and language seed 0. Each row covers 227 queries.

| Setting | Retrieval evidence | Figurines | Ramen | Teatime | Waldo Kitchen | Macro mIoU |
|---|---|---:|---:|---:|---:|---:|
| Paper (Table 1) | Scene-map captions, optional query image | 43.5 | 52.5 | 48.4 | 25.1 | 42.4 |
| Release, 96-token control | Adaptive image | 42.02 | 47.25 | 50.57 | 26.54 | 41.59 |
| Release, 256 tokens | Text only | 42.02 | 52.90 | 51.41 | 26.54 | 43.21 |
| **Release, 256 tokens** | **Adaptive image** | **42.02** | **52.90** | **51.41** | **26.54** | **43.21** |

Raising the retrieval budget from 96 to 256 let seven multi-group JSON
responses finish copying the predicted captions. All seven improved IoU, and
the other 220 prediction PNGs were byte-identical. Five complete responses
still failed the ID/caption check and counted as empty predictions. Adaptive
retrieval used the query image once across 227 instances. Its masks matched
paired text-only retrieval for all 227.

The following control supplies the query image on every retrieval. All models in this control share the earlier geometry, groups and DAM clips.

| Qwen model | Retrieval tokens | Figurines | Ramen | Teatime | Waldo Kitchen | Macro mIoU | Invalid | Empty masks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-VL-8B-Instruct | 96 | 40.70 | 49.96 | 47.89 | 28.17 | 41.68 | 3 | 14 |
| Qwen3.5-9B | 96 | 49.11 | 48.46 | 48.72 | 18.36 | 41.16 | 1 | 14 |
| Qwen3.5-27B | 96 | 55.08 | 55.95 | 72.38 | 40.29 | **55.92** | 3 | 8 |
| Qwen3.5-35B-A3B | 96 | 51.02 | 44.22 | 60.71 | 35.28 | 47.81 | 5 | 14 |
| Qwen3.5-35B-A3B | 512 | 51.02 | 44.22 | 60.85 | 35.28 | 47.84 | 1 | 10 |

For 35B-A3B, increasing the fixed-image budget from 96 to 512 recovered four
previously empty predictions in teatime. Their IoUs ranged from 0.06% to
7.11%, so the four-scene macro increased by 0.035 percentage points.

</details>

## Run

Prepare the [H100 environment](#nvidia-h100-setup), [Ref-LERF data](#data) and
[DA3 and RMBG models](#optional-models). Use the [H100 guide](docs/ref-lerf-reproduction.md)
for the four reconstructions, initial SAM2 masks and pinned model revisions.

<a id="five-seed-comparison"></a>

<details>
<summary>Reproduce the five-seed, four-model comparison</summary>

Follow the [H100 guide through initial SAM2 mask generation](docs/ref-lerf-reproduction.md#generate-the-initial-sam2-masks), then continue here in the same Bash shell. This uses the guide’s environment, four 20,000-step reconstructions and initial mask banks in `$RUN/scenes`. Run on two allocated H100s with their IDs in `CUDA_VISIBLE_DEVICES`. Set `CPUS_ONE` and `CPUS_TWO` to Linux CPU lists for 16 and 32 allowed logical CPUs respectively. This preserves the video encoder’s CPU affinity. Only 35B-A3B uses both GPUs.

```bash
set -euo pipefail
IFS=, read -r -a gpu <<< "${CUDA_VISIBLE_DEVICES:?}"
: "${gpu[1]:?Two allocated H100s required}" "${CPUS_ONE:?}" "${CPUS_TWO:?}"
unset VL_MODEL_REVISION MASK_SELECT MASK_BG_VALUE MAJORITY_EXCLUDE_BG MAJORITY_CHUNK_TARGET_MB
unset MAJORITY_RADIUS_SCALE MAJORITY_EARLY_STOP IMAGEIO_FFMPEG_EXE
out=$(mktemp -d "$RUN/five-seed.XXXXXXXX")
scripts="$ROOT/scripts"
models=(Qwen3-VL-8B-Instruct Qwen3.5-9B Qwen3.5-27B Qwen3.5-35B-A3B)
stage() { taskset -c "$cpus" "$@"; }
for n in 16 32; do
  cpus=$CPUS_ONE; if [[ $n == 32 ]]; then cpus=$CPUS_TWO; fi
  stage "$BASE_PY" -c 'import os, sys; assert len(os.sched_getaffinity(0)) == int(sys.argv[1])' "$n"
done

"$BASE_PY" - "$RUN/scenes" "${scenes[@]}" <<'PY'
from pathlib import Path
import re, sys, yaml
from src.dataloader.colmap_loader import read_extrinsics_binary
counts = {"figurines": 299, "ramen": 131, "teatime": 177, "waldo_kitchen": 187}
assert len(sys.argv[2:]) == len(counts) and set(sys.argv[2:]) == counts.keys(), "Expected four Ref-LERF scenes"
for scene in sys.argv[2:]:
    p = Path(sys.argv[1]) / scene
    cfg = yaml.safe_load((p / "config.yaml").read_text())
    ckpts = Path(cfg["model"]["model_path"]) / "checkpoints"
    checkpoint = p / "checkpoints/iter020000_model.pt"
    assert checkpoint.is_file() and checkpoint.stat().st_size, scene
    assert max(int(re.sub(r"\D", "", f.name)) for f in ckpts.iterdir()) == 20000, scene
    assert (ckpts / checkpoint.name).samefile(checkpoint), scene
    cameras = read_extrinsics_binary(Path(cfg["data"]["source_path"]) / "sparse/0/images.bin")
    expected = {Path(camera.name).stem + ".pt" for camera in cameras.values()}
    masks = list((p / "sam2_frame_masks_ours").glob("*.pt"))
    assert len(cameras) == len(expected) == counts[scene] and {m.name for m in masks} == expected, scene
    assert all(m.is_file() and m.stat().st_size for m in masks), scene
PY

for seed in 9453 1234 502130 130502 2026; do
  for s in "${scenes[@]}"; do (
    export CUDA_VISIBLE_DEVICES="${gpu[0]}" OPENVOXEL_OUTPUT_ROOT="$out/$seed/groups"
    export SVRASTER_OUTPUT_ROOT="$OPENVOXEL_OUTPUT_ROOT"
    cpus=$CPUS_ONE
    src="$OPENVOXEL_OUTPUT_ROOT/$s"
    mkdir -p "$src/work"; cd "$src/work"
    for key in config.yaml checkpoints sam2_frame_masks_ours; do
      ln -s "$RUN/scenes/$s/$key" "$src/$key"
    done
    printf '_base: cfg/lerf/%s.yaml\nseed: %s\n' "$s" "$seed" > grouping.yaml
    stage "$OPT_PY" "$scripts/run_grouping_lift.py" "$s" lerf "$PWD/grouping.yaml"
    stage "$BASE_PY" "$scripts/run_mask_to_visual_prompt_lift.py" "$s"
    "$BASE_PY" - "$src/full_videos" <<'PYCODE'
import re, sys
from pathlib import Path
objects = [p for p in Path(sys.argv[1]).glob("object_*") if p.is_dir()]
assert objects, sys.argv[1]
for obj in objects:
    for name in ("topk_image.mp4", "topk_mask.mp4"):
        with (obj / name).open("rb") as f:
            assert re.search(rb"\bthreads=23 lookahead_threads=3 sliced_threads=0\b", f.read(100_000)), f.name
PYCODE
    stage "$BASE_PY" "$scripts/run_dam_captioning_ref_ovs.py" --dataset_name "$s" --seed "$seed" --prompt-variant no_icl

    for name in "${models[@]}"; do (
      if [[ $name == Qwen3.5-35B-A3B ]]; then
        export CUDA_VISIBLE_DEVICES="${gpu[0]},${gpu[1]}"; cpus=$CPUS_TWO
      fi
      export OPENVOXEL_OUTPUT_ROOT="$out/$seed/$name"
      export SVRASTER_OUTPUT_ROOT="$OPENVOXEL_OUTPUT_ROOT"
      dst="$OPENVOXEL_OUTPUT_ROOT/$s"; model="Qwen/$name"
      mkdir -p "$dst/work" "$dst/full_videos"; cd "$dst/work"
      for key in config.yaml checkpoints feats voxel_ids.pt prune_mask.pt pruned_model.pt all_captions_dam; do
        ln -s "$src/$key" "$dst/$key"
      done
      for clip in "$src"/full_videos/object_*; do
        obj="$dst/full_videos/${clip##*/}"; mkdir "$obj"
        ln -s "$clip/topk_image.mp4" "$clip/topk_mask.mp4" "$obj/"
      done
      stage "$BASE_PY" "$scripts/run_qwenvl_reason_caption_ref_ovs_modified.py" "$s" "$model" "$seed"
      stage "$BASE_PY" "$scripts/run_group_and_caption_to_scene_graph.py" "$s"
      stage "$BASE_PY" "$scripts/run_qwenvl_ref_seg.py" "$s" "$model" "$seed" \
        --query-image --retrieval-image --adaptive-retrieval-image --retrieval-max-new-tokens 256 > "$dst/retrieval.log"
      stage "$BASE_PY" "$scripts/evaluate_ref_lerf.py" "$s" --seed "$seed" \
        --output-root "$OPENVOXEL_OUTPUT_ROOT" --report "$dst/report.json"
    ); done
  ); done
done
```

Each model produces 20 reports at `$out/<seed>/<model>/<scene>/report.json`. For each seed, average the four scene-level `metrics.miou` values, then average the five seed means and multiply by 100. Each seed covers 63 Figurines, 76 Ramen, 59 Teatime and 29 Waldo Kitchen queries.

</details>

<details>
<summary>Run and evaluate one scene with the default wrappers</summary>

From the checkout root, with the environment active and the data prepared:

```bash
./scripts/run.sh figurines
SEEDS=0 ./scripts/run_ref_lerf_sentence.sh figurines
python scripts/evaluate_ref_lerf.py figurines --seed 0
```

Omit the scene argument from the first two commands to process all four scenes.
The wrappers default to DA3 and RMBG disabled. Predictions go to
`outputs/lerf/<scene>/`. For the H100 recipe's output, pass
`--output-root "$RUN/scenes"` to the evaluator.

</details>

<details>
<summary>Language settings and evaluation inputs</summary>

The four scenes share the downstream prompt and decoding settings in
`cfg/lerf/downstream.yaml`. The wrapper accepts `VL_MODEL` for a model from
the results table. With `QUERY_IMAGE=on`, Qwen rephrases the expression using
the predicted map and the query image. With `QUERY_IMAGE=off`, it uses the
expression and map alone. The image policy for subsequent retrieval is set
separately.

For the earlier single-seed adaptive and text-only comparison, follow the
[paired 8B commands](docs/ref-lerf-reproduction.md#run-the-paired-text-only-control).
They keep the canonical queries fixed and write each condition to its own output.

In the reported runs, the reconstruction uses all registered cameras, including
all 22 views from which the 227 queries are evaluated. SAM2 processes those
images. Grouping uses a subset of views, and captioning uses clips selected
for each predicted group. The evaluator reads the annotated masks after
predictions have been saved.

</details>

### Free-form query demo

After the five-seed run, launch Gradio on one model’s scene maps and clips. For example:

```bash
python scripts/demo.py --output-root "$out/9453/Qwen3-VL-8B-Instruct"
```

For the guide’s seed-0 run, use `--output-root "$RUN/scenes"`. For a default wrapper run, omit `--output-root` to read `outputs/lerf/`.

<details>
<summary>Render and inspect your results</summary>

To render a flythrough from the guide’s seed-0 run, use the provided shot
list. Its 12 queries were selected for visualization after evaluation (IoU of
at least 85% in their annotated views).

```bash
python scripts/render_query_flythrough.py assets/openvoxel-query-shots-v2.json \
  outputs/query-flythrough.mp4 --output-root "$RUN/scenes" --seed 0
```

For reconstruction and grouping views after the five-seed run:

```bash
python scripts/visualize_svr.py figurines --output-root "$RUN/scenes"
python scripts/visualize_grouping.py figurines --label-ids --output-root "$out/9453/groups"
python scripts/render_grouping_flythrough.py figurines --output-root "$out/9453/groups"
```

</details>

## Environment

### NVIDIA H100 setup

From the checkout root, create a fresh Conda environment and build the CUDA
extensions for compute capability 9.0:

```bash
OPENVOXEL_SOURCE_ENV= SAM2_ROOT="$PWD/third_party/sam2" ./install-H100.sh
conda activate openvoxel_h100
```

The H100 environment installs SVRaster as an isolated wheel. Leave the
repository's `cuda/` directory off `PYTHONPATH` when using this environment.

<details>
<summary>NVIDIA A100 setup</summary>

The A100 installer creates `openvoxel` with Python 3.10, CUDA 12.6,
PyTorch 2.7.0 and torchvision 0.22.0. It builds the local CUDA extension,
installs SAM 2 under a sibling `sam2_repo/`, downloads its checkpoints and
fetches the pinned MASt3R source. Run from the checkout root with Conda, Git,
internet access and a CUDA 12.6-compatible NVIDIA driver:

```bash
./install-A100.sh
conda activate openvoxel
```

</details>

<details>
<summary>Manual setup for other CUDA systems</summary>

Install a compatible PyTorch build, then install the remaining dependencies,
local CUDA extension and isolated DAM dependencies:

```bash
python -m pip install -r requirements.txt
python -m pip install --no-build-isolation -e cuda
./scripts/install_dam_dependencies.sh
```

SAM2 also needs `sam2.1_hiera_large.pt` in the installed SAM2 repository's
`checkpoints/` directory. To generate depth priors from the public scene
archive, place MASt3R at `third_party/mast3r` or set `MAST3R_REPO_PATH`.

</details>

Optional upstream packages are user-managed and may install their own
dependencies separately from OpenVoxel's required dependency set.

## Data

Obtain the public Ref-LERF benchmark yourself from
[`FudanCVL/Ref-Lerf`](https://huggingface.co/datasets/FudanCVL/Ref-Lerf):

```bash
./scripts/prepare_data.sh /absolute/path/to/Ref-lerf.zip
```

This helper only extracts and arranges the local archive; it does not download data.
Review the upstream dataset and underlying scene/image terms before use.

<details>
<summary>Stage the matching RGB images and COLMAP cameras for reconstruction</summary>

The Fudan archive used for the release measurements includes undistorted RGB
and a matching PINHOLE COLMAP model in each scene's `sparse/0/`. Stage them
under the reconstruction root before training. Starting from a fresh checkout:

```bash
for scene in figurines ramen teatime waldo_kitchen; do
    mkdir -p "datasets/lerf_mask/$scene/sparse"
    cp -R "datasets/Ref-lerf/$scene/images" "datasets/lerf_mask/$scene/"
    cp -R "datasets/Ref-lerf/$scene/sparse/0" "datasets/lerf_mask/$scene/sparse/"
done
```

The benchmark annotations and masks stay under `datasets/Ref-lerf/`. For a
different reconstruction, supply its own matching images and PINHOLE model.

</details>

## Optional models

### Depth Anything 3

Depth Anything 3 is an experimental, **optional and disabled-by-default**,
user-managed integration. OpenVoxel does not install DA3 or its dependencies,
or download DA3 weights. Obtain and install the source yourself following the
[upstream DA3 instructions](https://github.com/ByteDance-Seed/depth-anything-3),
and obtain the model files yourself from the
[DA3-BASE model repository](https://huggingface.co/depth-anything/DA3-BASE).
Review the applicable upstream licenses before use.

Integration-tested revisions (reference only; not automatically fetched):
- Source: `3fe327a6abe2e5db95b54444ea95463dbfef5610`.
- DA3-BASE weights: `f4a6c9b3c95e41c82048423d3493a81ec3fa810e`.

Set `DA3_REPO_PATH` to your source checkout, and `DA3_MODEL_PATH` to your local
snapshot containing `config.json` and `model.safetensors`. Missing local files
produce an error, with no remote fallback. The default OpenVoxel installers do
not install DA3 or evo; any upstream optional dependencies are user-managed.

```bash
DA3_REPO_PATH=/absolute/path/to/depth-anything-3 \
DA3_MODEL_PATH=/absolute/path/to/DA3-BASE \
OPENVOXEL_ENABLE_DA3=1 \
SVRASTER_OUTPUT_ROOT=outputs/lerf_da3 \
./scripts/run.sh figurines
```

Set `OPENVOXEL_OUTPUT_ROOT` to the same absolute directory as
`SVRASTER_OUTPUT_ROOT` for subsequent grouping and language stages.

### Optional RMBG background removal (user-managed)

BRIA RMBG-2.0 is optional and **disabled by default**, like the DA3 integration.
OpenVoxel does not download, install, patch, embed, or redistribute RMBG model
weights, custom model code, or RMBG-specific dependencies. Obtain access and
follow the setup instructions on the [official BRIA RMBG-2.0 model page](https://huggingface.co/briaai/RMBG-2.0)
yourself, including accepting any applicable access conditions and license terms.
Install its required dependencies in your active environment and obtain a complete
local model directory containing `config.json`, weights, and required custom code.
The default location is `third_party/RMBG-2.0`; alternatively specify an absolute
local path with `RMBG_MODEL_PATH`. Do not add these external files to Git.

After completing upstream setup, explicitly enable the integration:

```bash
RMBG_MODEL_PATH=/absolute/path/to/RMBG-2.0 \
OPENVOXEL_ENABLE_RMBG=1 \
SEEDS=0 ./scripts/run_ref_lerf_sentence.sh
```

These environment variables also apply to direct `run_grouping_lift.py` calls.
The loader uses the local directory with `local_files_only=True`; missing or
incomplete model files/dependencies cause an error, not a download or silent
fallback. Loading uses `trust_remote_code=True` for the user-provided custom
model code: review and trust that code before enabling it. Local-only loading
is not a security sandbox for that code.

With RMBG disabled, grouping treats every pixel as foreground for the RMBG mask.

Optional status does not waive upstream license obligations.

## Layout

- `train.py`, `src/`, and `cuda/`: inherited and modified SVRaster scene reconstruction. This integrated stack includes Inria/MPII Gaussian-Splatting-derived portions that cannot be cleanly separated into a standalone directory without restructuring the Python and CUDA/C++ implementation; see `ATTRIBUTIONS.md` and `LICENSE_inria.md`.
- `scripts/run.sh`: builds the four SVRaster Ref-LERF scenes.
- `scripts/prepare_data.sh`: prepares a user-provided local Ref-LERF archive (no downloads).
- `scripts/run_ref_lerf_sentence.sh`: runs grouping, captioning, scene-map
  construction, and referring-expression segmentation.
- `cfg/lerf/`: scene-specific grouping settings.
- `assets/caption_refine_example/`: paired caption text for seven examples. Release inference uses example-free prompts.
- `datasets/`: local benchmark inputs; intentionally ignored by Git.
- `outputs/`: generated models and predictions; intentionally ignored by Git.

## Citation

If you use OpenVoxel, please cite:

```bibtex
@inproceedings{huang2026openvoxel,
  title     = {OpenVoxel: Training-Free Grouping and Captioning Voxels for Open-Vocabulary 3D Scene Understanding},
  author    = {Huang, Sheng-Yu and Choe, Jaesung and Wang, Yu-Chiang Frank and Sun, Cheng},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  year      = {2026}
}
```

Paper: [arXiv:2601.09575](https://arxiv.org/abs/2601.09575).

## License

Full license text: [`LICENSE`](LICENSE). Official source: [NVIDIA Non-Commercial License PDF](https://developer.download.nvidia.com/licenses/NVIDIA-OneWay-Noncommercial-License-22Mar2022.pdf).

See [Governing Terms](#governing-terms) and
[Additional Information](#additional-information) below for the applicable
OpenVoxel license and third-party information.

OpenVoxel incorporates and modifies SVRaster, whose retained license is in
[`LICENSES/SVRASTER-LICENSE.md`](LICENSES/SVRASTER-LICENSE.md). Some inherited
portions remain subject to the Inria and Max Planck Institut for Informatik
Gaussian-Splatting License in [`LICENSE_inria.md`](LICENSE_inria.md). Additional
source and dependency notices are provided in [`NOTICE`](NOTICE) and
[`ATTRIBUTIONS.md`](ATTRIBUTIONS.md). A more specific notice in a source file
controls for that file or portion.

Model weights, datasets, downloaded repositories, and generated artifacts are
not part of the OpenVoxel source license. In particular, DAM weights, MASt3R /
DUSt3R checkpoints, Depth Anything models, SAM 2, Qwen models, and Ref-LERF data
remain subject to their respective upstream licenses and terms. Users are
responsible for obtaining those components and verifying that their intended
use is permitted.

## Acknowledgements

OpenVoxel builds on SVRaster and uses or interfaces with Describe Anything,
Qwen3-VL, SAM 2, MASt3R / DUSt3R, Depth Anything, and Ref-LERF. We thank their
authors and contributors. See [`ATTRIBUTIONS.md`](ATTRIBUTIONS.md) for links,
versions, and licensing notes.

## External Materials Notice and Disclaimer

NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or interacts with external materials. Those retrieved materials are not distributed with this software and are governed solely by separate terms, conditions and licenses. You are solely responsible for finding, reviewing and complying with all applicable terms, conditions, and licenses, and for verifying the security, integrity and suitability of any retrieved materials for your specific use case. This software is provided "AS IS", without warranty of any kind. The author makes no representations or warranties regarding any retrieved materials, and assumes no liability for any losses, damages, liabilities or legal consequences from your use or inability to use this software or any retrieved materials. Use this software and the retrieved materials at your own risk.

## Third-Party Software

This project will download and install additional third-party open source software projects. Review the license terms of these open source projects before use.

Default dependency setup and runtime scripts retrieve required external packages
and models. Datasets and optional DA3/RMBG materials are obtained separately by
users from the upstream links; OpenVoxel does not download those optional
materials or datasets. See the External Materials Notice and Disclaimer above,
[NOTICE](NOTICE), and [ATTRIBUTIONS.md](ATTRIBUTIONS.md).

## GOVERNING TERMS

The software is governed by [NVIDIA Non-Commercial License](https://developer.download.nvidia.com/licenses/NVIDIA-OneWay-Noncommercial-License-22Mar2022.pdf).

### Additional Information

The software includes files from [GitHub - graphdeco-inria/gaussian-splatting: Original reference implementation of "3D Gaussian Splatting for Real-Time Radiance Field Rendering"](https://github.com/graphdeco-inria/gaussian-splatting) and [GitHub - graphdeco-inria/diff-gaussian-rasterization at 9c5c2028f6fbee2be239bc4c9421ff894fe4fbe0](https://github.com/graphdeco-inria/diff-gaussian-rasterization/tree/9c5c2028f6fbee2be239bc4c9421ff894fe4fbe0), which are subject to the terms of the Gaussian-Splatting License (a copy the license is available at [diff-gaussian-rasterization/LICENSE.md at 9c5c2028f6fbee2be239bc4c9421ff894fe4fbe0 · graphdeco-inria/diff-gaussian-rasterization · GitHub](https://github.com/graphdeco-inria/diff-gaussian-rasterization/blob/9c5c2028f6fbee2be239bc4c9421ff894fe4fbe0/LICENSE.md)).  Each user is responsible for checking the content of the software and the applicable licenses and determining if suitable for the intended use.
