# Reproduce the four-scene Ref-LERF results

Start with Fudan’s public RGB and PINHOLE cameras. Train one SVRaster reconstruction per scene for 20,000 updates with seed 3721 and DA3, then generate the initial SAM2 masks with seed 30678. Follow this guide through mask generation and return to the [five-seed commands](../README.md#five-seed-comparison) for grouping with RMBG, DAM and Qwen. Those commands use the same experiment seed for all three stages. The seed-0 sections below describe the earlier language controls.

## Set up a fresh run

Follow the [H100 environment](../README.md#nvidia-h100-setup), [Fudan data preparation](../README.md#data), and [optional model setup](../README.md#optional-models) in the README. Start with a working Conda installation. From the checkout root, run `OPENVOXEL_SOURCE_ENV= SAM2_ROOT="$PWD/third_party/sam2" bash ./install-H100.sh` to create a fresh environment. The installer pins SAM2 at `2b90b9f5ceec907a1c18123530e92e794ad901a4`. The tested `sam2.1_hiera_large.pt` SHA-256 is `2647878d5dfa5098f2f8649825738a9345572bae2d4350a2468587ece47dd318`.

Complete the README's RGB and `sparse/0` copy for each scene. The tested `Ref-lerf.zip` SHA-256 is `2cb32c82a21d02f60cec377ec77fcb1b9b4f23da96757416205183ed64b76ad9`. Keep each scene's undistorted images and PINHOLE camera/point files together. On first load, OpenVoxel may rewrite the archive's float32 PLY from the binary COLMAP model as a float64 PLY. Point order, colors and XYZ cast back to float32 matched in the release run.

Run the remaining Bash blocks in the same shell, starting at the checkout root after `conda activate openvoxel_h100`. Set `OPT_PY` to the absolute Python executable for the optional packages. The verified H100 run used a venv created with the base environment's `python -m venv --system-site-packages`, then installed DA3, `kornia==0.8.2` and `timm==1.0.31` there. The H100 installer pins PyTorch 2.7.0+cu126 and Transformers 5.15.0 for Qwen. DAM uses its separate Transformers 4.46.3. In the active base environment, install the video and language package versions used for these measurements before creating the optional venv:

```bash
python -m pip install imageio==2.38.0 imageio-ffmpeg==0.8.2 qwen-vl-utils==0.0.14 av==17.1.0 accelerate==1.15.0
```

Use the README's tested DA3 source and DA3-BASE revisions for `DA3_REPO_PATH` and `DA3_MODEL_PATH`. For `RMBG_MODEL_PATH`, use the complete `briaai/RMBG-2.0` snapshot at `6a88d6a65119856a743be87ec1e6bee6f08e1f93`, obtained with a Hugging Face account granted access by BRIA. To isolate public model downloads, point `HF_HOME` and `TORCH_HOME` at fresh checkout-local cache directories before fetching weights, and authenticate for gated downloads using your own account.

```bash
set -eo pipefail
export ROOT="$PWD"
: "${OPT_PY:?}" "${DA3_REPO_PATH:?}" "${DA3_MODEL_PATH:?}" "${RMBG_MODEL_PATH:?}"
export DA3_REPO_PATH DA3_MODEL_PATH RMBG_MODEL_PATH
export OPENVOXEL_ENABLE_DA3=1 OPENVOXEL_ENABLE_RMBG=1 OPENVOXEL_USE_INSTALLED_CUDA=1
export MAST3R_REPO_PATH="$ROOT/third_party/mast3r" PYTHONPATH="$ROOT" PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
unset VL_MODEL_REVISION SAM2_CONFIG SAM2_RESUME GROUPING_CONFIG GEOMETRY_PROFILE IMAGEIO_FFMPEG_EXE
unset MASK_SELECT MASK_BG_VALUE MAJORITY_EXCLUDE_BG MAJORITY_CHUNK_TARGET_MB MAJORITY_RADIUS_SCALE MAJORITY_EARLY_STOP
BASE_PY="$(command -v python)"
mkdir -p "$ROOT/outputs"
export RUN="$(mktemp -d "$ROOT/outputs/ref-lerf.XXXXXXXX")"
export SVRASTER_OUTPUT_ROOT="$RUN/scenes" OPENVOXEL_OUTPUT_ROOT="$RUN/scenes"
mkdir -p "$RUN/reports"
scenes=(figurines ramen teatime waldo_kitchen)
for s in "${scenes[@]}"; do
  test -s "$ROOT/datasets/lerf_mask/$s/sparse/0/images.bin"
  test ! -e "$ROOT/datasets/lerf_mask/$s/mono_priors"
done
```

## Train geometry and handle the last teatime view

There are 177 registered views in teatime. DA3's alignment can fail on the final one-view batch. Before training, run the native DA3 helper on the last three registered cameras and retain the last view's depth and quantization data. Training then computes the first 176 views in eleven batches of 16. This preserves the camera context used for the reported result.

```bash
"$OPT_PY" - <<'PY'
import os, shutil, tempfile
from pathlib import Path
import torch
from src.config import cfg, update_config
from src.dataloader.data_pack import DataPack
from src.utils.mono_utils import prepare_depthanythingv3
from src.utils.system_utils import seed_everything

root = Path(os.environ["ROOT"])
scene = root / "datasets/lerf_mask/teatime"
profiles = root / "cfg/geometry"
update_config([str(profiles / "geosvr_ref_lerf.yaml"), str(profiles / "geosvr_da3_ref_lerf.yaml")],
              ["--source_path", str(scene)])
seed_everything(cfg.procedure.seed)
cams = DataPack(cfg.data, cfg.model.white_background).get_train_cameras()
assert len(cams) == 177
assert [c.image_name for c in cams[-3:]] == ["frame_00178", "frame_00179", "frame_00180"]
relative = Path("mono_priors/depthanythingv3_da3-base")
target = scene / relative
with tempfile.TemporaryDirectory(dir=os.environ["RUN"]) as scratch:
    prepare_depthanythingv3(cams[-3:], scratch, repo_path=os.environ["DA3_REPO_PATH"],
                            model_path=os.environ["DA3_MODEL_PATH"])
    assert torch.isfinite(cams[-1].depthanythingv3).all()
    target.mkdir(parents=True)
    for suffix in (".png", ".npy"):
        name = cams[-1].image_name + suffix
        shutil.copy2(Path(scratch) / relative / name, target / name)
PY

for s in "${scenes[@]}"; do
  "$OPT_PY" "$ROOT/train.py" --cfg_files "$ROOT/cfg/geometry/geosvr_ref_lerf.yaml" \
    "$ROOT/cfg/geometry/geosvr_da3_ref_lerf.yaml" --seed 3721 \
    --source_path "$ROOT/datasets/lerf_mask/$s" --model_path "$RUN/scenes/$s" \
    --depthanythingv3_repo_path "$DA3_REPO_PATH" --depthanythingv3_model_path "$DA3_MODEL_PATH" \
    --mast3r_repo_path "$MAST3R_REPO_PATH"
  test -s "$RUN/scenes/$s/checkpoints/iter020000_model.pt"
done
```

## Generate the initial SAM2 masks

Run once per scene in the fresh output tree. The shipped SAM2 configurations regenerate the mask directory.

```bash
for s in "${scenes[@]}"; do (
  mkdir -p "$RUN/work/$s" "$RUN/scenes/$s/sam2_frame_masks_ours"
  cd "$RUN/work/$s"
  "$BASE_PY" "$ROOT/scripts/gen_sam2_frame_masks.py" "$s" lerf "$ROOT/cfg/lerf/${s}_sam2.yaml"
); done
```

Continue with the [five-seed, four-model comparison](../README.md#five-seed-comparison). Its byte-identical 8B rerun used the same previously generated checkpoints and initial masks on both nodes. Those artifacts are not distributed with this repository. Training new geometry can change downstream scores.

## Run the seed-0 adaptive 8B control

The following commands reproduce the seed-0 procedure using the grouping configuration in the current checkout. The historical scores in the README used earlier grouping settings. Each worker used one H100 and 16 visible logical CPUs (8 cores × 2 threads). Keep this affinity during video generation. The measured environment used imageio 2.38.0 and imageio-ffmpeg 0.8.2 with bundled FFmpeg `n9.0.2-17-g2a571b6068-20260930`. The check below reads the x264 settings from each RGB and mask clip before DAM decodes it. CPU affinity can change encoding and the resulting captions.

```bash
qwen=Qwen/Qwen3-VL-8B-Instruct
for s in "${scenes[@]}"; do (
  cd "$RUN/work/$s"
  "$OPT_PY" "$ROOT/scripts/run_grouping_lift.py" "$s" lerf "$ROOT/cfg/lerf/$s.yaml"
  "$BASE_PY" "$ROOT/scripts/run_mask_to_visual_prompt_lift.py" "$s"
  "$BASE_PY" - "$RUN/scenes/$s/full_videos" <<'PY'
import re, sys
from pathlib import Path
root = Path(sys.argv[1])
clips = [p for kind in ("image", "mask") for p in root.glob(f"object_*/topk_{kind}.mp4")]
assert clips
for p in clips:
    with p.open("rb") as f:
        assert re.search(rb"\bthreads=23 lookahead_threads=3 sliced_threads=0\b", f.read(100_000)), p
PY
  "$BASE_PY" "$ROOT/scripts/run_dam_captioning_ref_ovs.py" --dataset_name "$s" --seed 0 --prompt-variant no_icl
  "$BASE_PY" "$ROOT/scripts/run_qwenvl_reason_caption_ref_ovs_modified.py" "$s" "$qwen" 0
  "$BASE_PY" "$ROOT/scripts/run_group_and_caption_to_scene_graph.py" "$s"
  "$BASE_PY" "$ROOT/scripts/run_qwenvl_ref_seg.py" "$s" "$qwen" 0 \
    --query-image --retrieval-image --adaptive-retrieval-image > "$RUN/reports/$s.adaptive.log"
  "$BASE_PY" "$ROOT/scripts/evaluate_ref_lerf.py" "$s" --seed 0 --output-root "$RUN/scenes" \
    --report "$RUN/reports/$s.adaptive.json"
); done
```

## Run the paired text-only control

Reuse the exact canonical expression produced for each frame and raw query above. The map, geometry and image-assisted rephrasing are shared. Only the retrieval image policy changes.

```bash
for s in "${scenes[@]}"; do (
  export OPENVOXEL_OUTPUT_ROOT="$RUN/paired-text"
  mkdir -p "$OPENVOXEL_OUTPUT_ROOT"; dst="$OPENVOXEL_OUTPUT_ROOT/$s"; mkdir "$dst"; cd "$dst"
  for key in config.yaml checkpoints feats voxel_ids.pt prune_mask.pt pruned_model.pt scene_map.json; do
    ln -s "$RUN/scenes/$s/$key" "$dst/$key"
  done
  "$BASE_PY" - "$RUN/reports/$s.adaptive.log" "$dst/canonical.json" "$RUN/reports/$s.adaptive.json" <<'PY'
import json, sys
from pathlib import Path
log, out, report = map(Path, sys.argv[1:])
rows = []
for line in log.read_text().splitlines():
    key, _, value = line.partition(":")
    if key == "dealing with view": frame = value.strip()
    if key == "RAW_QUERY": raw = value.strip()
    if key == "CANONICAL_QUERY":
        rows.append(dict(query_frame=frame, raw_query=raw, canonical_query=value.strip()))
expected = json.loads(report.read_text())["counts"]["annotated_instances"]
assert len(rows) == len({(r["query_frame"], r["raw_query"]) for r in rows}) == expected
out.write_text(json.dumps(rows))
PY
  "$BASE_PY" "$ROOT/scripts/run_qwenvl_ref_seg.py" "$s" "$qwen" 0 --query-image \
    --no-query-rephrase --load-canonical-queries "$dst/canonical.json" --no-retrieval-image
  "$BASE_PY" "$ROOT/scripts/evaluate_ref_lerf.py" "$s" --seed 0 --output-root "$OPENVOXEL_OUTPUT_ROOT" \
    --report "$RUN/reports/$s.paired-text.json"
); done
```

For both rows, use the original benchmark query-frame RGB and annotations under `datasets/Ref-lerf`. The evaluator expects **63, 76, 59 and 29** scored instances in the scene order above, with zero missing and extra predictions. Multiply each report's `metrics.miou` by 100 for the scene percentage. The macro mean gives each of the four scenes equal weight.

## Compare Qwen model families at seed 0

These commands use the seed-0 groups above for the earlier retrieval controls. The main [five-seed comparison](../README.md#five-seed-comparison) generates separate groups for each experiment seed.

Each model refines the same DAM captions and builds its own map. The fixed-image comparison supplies RGB on every retrieval. The release comparison uses adaptive RGB and 256 retrieval tokens. Each condition generates its own image-assisted query rephrasing. Conditions for the same model share its predicted map. The 8B revision comes from the shared downstream YAML, and the Qwen3.5 revisions are selected by model ID. [Model revision resolver](../scripts/qwen_models.py)

The official snapshots used here are [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/tree/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b), [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B/tree/c202236235762e1c871ad0ccb60c8ee5ba337b9a), [Qwen3.5-27B](https://huggingface.co/Qwen/Qwen3.5-27B/tree/fc05daec18b0a78c049392ed2e771dde82bdf654), and [Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B/tree/59d61f3ce65a6d9863b86d2e96597125219dc754).

All four use their native processor and chat template. For the three Qwen3.5 models, the runner supplies 2 fps video metadata and selects direct-answer mode (`enable_thinking=False`). The 8B path keeps its original processor defaults. The 35B-A3B run used two H100s for each inference worker. Make both devices visible when running that model.

```bash
compare_model() (
  model=$1; tokens=$2; mode=${3:-always}
  image_args=(--retrieval-image)
  if [[ $mode == adaptive ]]; then image_args+=(--adaptive-retrieval-image); fi
  export OPENVOXEL_OUTPUT_ROOT="$RUN/models/${model##*/}-$tokens-$mode"
  mkdir -p "$RUN/models"; mkdir "$OPENVOXEL_OUTPUT_ROOT"
  for s in "${scenes[@]}"; do (
    src="$RUN/scenes/$s"; dst="$OPENVOXEL_OUTPUT_ROOT/$s"
    mkdir -p "$dst/full_videos" "$dst/work"; cd "$dst/work"
    for key in config.yaml checkpoints feats voxel_ids.pt prune_mask.pt pruned_model.pt all_captions_dam; do
      ln -s "$src/$key" "$dst/$key"
    done
    if [[ $tokens == 96 && $mode == always ]]; then
      for clip in "$src"/full_videos/object_*; do
        obj="$dst/full_videos/${clip##*/}"; mkdir "$obj"
        ln -s "$clip/topk_image.mp4" "$clip/topk_mask.mp4" "$obj/"
      done
      "$BASE_PY" "$ROOT/scripts/run_qwenvl_reason_caption_ref_ovs_modified.py" "$s" "$model" 0
      "$BASE_PY" "$ROOT/scripts/run_group_and_caption_to_scene_graph.py" "$s"
    else
      map="$RUN/models/${model##*/}-96-always/$s/scene_map.json"
      test -s "$map"
      ln -s "$map" "$dst/scene_map.json"
    fi
    "$BASE_PY" "$ROOT/scripts/run_qwenvl_ref_seg.py" "$s" "$model" 0 \
      --query-image "${image_args[@]}" --retrieval-max-new-tokens "$tokens"
    "$BASE_PY" "$ROOT/scripts/evaluate_ref_lerf.py" "$s" --seed 0 --output-root "$OPENVOXEL_OUTPUT_ROOT" \
      --report "$dst/report.json"
  ); done
)
compare_model Qwen/Qwen3-VL-8B-Instruct 96
compare_model Qwen/Qwen3.5-9B 96
compare_model Qwen/Qwen3.5-27B 96
compare_model Qwen/Qwen3.5-35B-A3B 96
compare_model Qwen/Qwen3.5-35B-A3B 512
for name in Qwen3.5-9B Qwen3.5-27B Qwen3.5-35B-A3B; do
  compare_model "Qwen/$name" 256 adaptive
done
```
