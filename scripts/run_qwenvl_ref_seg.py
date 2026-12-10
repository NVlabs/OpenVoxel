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
import argparse
import hashlib
import random
import sys
import shutil
from pathlib import Path

parser = argparse.ArgumentParser(description="Run Ref-LERF query refinement and retrieval.")
parser.add_argument("dataset_name")
parser.add_argument("vl_model_name")
parser.add_argument("seed", nargs="?", type=int, default=int(os.environ.get("DAM_SEED", "2026")))
parser.add_argument(
    "--retrieval-max-new-tokens", type=int, metavar="N",
    help="Override the retrieval output budget. Query rephrasing keeps its own budget.",
)
parser.add_argument(
    "--model-revision",
    default=os.environ.get("VL_MODEL_REVISION"),
    help="Pin the selected VLM to a Hub revision (defaults from downstream.yaml).",
)
query_image_group = parser.add_mutually_exclusive_group()
query_image_group.add_argument(
    "--query-image",
    dest="use_query_image",
    action="store_true",
    help="Use the target-view RGB image to refine visible query attributes.",
)
query_image_group.add_argument(
    "--no-query-image",
    dest="use_query_image",
    action="store_false",
    help=(
        "Canonicalize without target-view RGB; the raw query and predicted "
        "scene map remain available."
    ),
)
parser.set_defaults(use_query_image=None)
retrieval_image_group = parser.add_mutually_exclusive_group()
retrieval_image_group.add_argument(
    "--retrieval-image",
    dest="use_retrieval_image",
    action="store_true",
    help="Use the target-view RGB image as supporting retrieval evidence.",
)
retrieval_image_group.add_argument(
    "--no-retrieval-image",
    dest="use_retrieval_image",
    action="store_false",
    help="Perform caption-first retrieval from text and world positions only.",
)
parser.set_defaults(use_retrieval_image=None)
parser.add_argument(
    "--adaptive-retrieval-image",
    action="store_true",
    help=(
        "Attach the optional retrieval image only when the canonical head noun "
        "is a scene-agnostic broad visual class."
    ),
)
parser.add_argument(
    "--image-max-pixels",
    type=int,
    default=None,
    help=(
        "Optional shared maximum pixel budget for every still image supplied "
        "to the VLM. This bounds visual tokens consistently across scenes."
    ),
)
parser.add_argument(
    "--head-filter-scene-map",
    action="store_true",
    help=(
        "For concrete-head direct retrieval, restrict the scene map to predicted "
        "nodes with a compatible caption head plus explicitly named anchors. "
        "Vague queries retain the complete predicted map."
    ),
)
parser.add_argument(
    "--load-canonical-queries",
    help=(
        "Load exact canonical queries from a verified JSON cache keyed by "
        "query frame and raw query. Requires --no-query-rephrase."
    ),
)
rephrase_group = parser.add_mutually_exclusive_group()
rephrase_group.add_argument("--query-rephrase", dest="use_query_rephrase", action="store_true")
rephrase_group.add_argument("--no-query-rephrase", dest="use_query_rephrase", action="store_false")
parser.set_defaults(use_query_rephrase=True)
parser.add_argument(
    "--adaptive-query-rephrase",
    action="store_true",
    help=(
        "Use image-assisted canonicalization only for expressions whose target "
        "head is linguistically vague; preserve concrete raw heads verbatim."
    ),
)
args = parser.parse_args()
if args.retrieval_max_new_tokens is not None and args.retrieval_max_new_tokens < 1:
    parser.error("--retrieval-max-new-tokens must be positive")

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
print("PROJECT_ROOT:", PROJECT_ROOT)

from qwen_models import format_qwen_messages, load_qwen_pinned, resolve_qwen_revision
from qwen_vl_utils import process_vision_info
import torch
import cv2
import numpy as np
import yaml
from PIL import Image
from language_prompts import (
    PROMPT_SUITE_VERSION,
    QUERY_REPHRASE_SYSTEM_PROMPT as SHARED_QUERY_REPHRASE_SYSTEM_PROMPT,
    RETRIEVAL_SYSTEM_PROMPT_V2,
    RETRIEVAL_SYSTEM_PROMPT_V4,
)

RETRIEVAL_PROMPT_VARIANT = PROMPT_SUITE_VERSION
RETRIEVAL_PROMPT_SHA256 = hashlib.sha256(
    (RETRIEVAL_SYSTEM_PROMPT_V2 + "\0" + RETRIEVAL_SYSTEM_PROMPT_V4).encode("utf-8")
).hexdigest()
QUERY_REPHRASE_PROMPT_VARIANT = PROMPT_SUITE_VERSION
QUERY_REPHRASE_PROMPT_SHA256 = hashlib.sha256(
    SHARED_QUERY_REPHRASE_SYSTEM_PROMPT.encode("utf-8")
).hexdigest()
print("RETRIEVAL_PROMPT_VARIANT:", RETRIEVAL_PROMPT_VARIANT)
print("RETRIEVAL_PROMPT_SHA256:", RETRIEVAL_PROMPT_SHA256)
print("QUERY_REPHRASE_PROMPT_VARIANT:", QUERY_REPHRASE_PROMPT_VARIANT)
print("QUERY_REPHRASE_PROMPT_SHA256:", QUERY_REPHRASE_PROMPT_SHA256)

SEED = args.seed


random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)


dataset_name = args.dataset_name
vl_model_name = args.vl_model_name  # e.g., "Qwen/Qwen3-VL-8B-Instruct"
retrieval_config_path = os.path.join(PROJECT_ROOT, "cfg", "lerf", "downstream.yaml")
with open(retrieval_config_path, "r") as f:
    retrieval_config = yaml.safe_load(f) or {}
configured_reasoning = retrieval_config.get("reasoning", {})
model_revision = resolve_qwen_revision(vl_model_name, args.model_revision, configured_reasoning)
print("VLM_REVISION:", model_revision or "unpinned")

from output_paths import scene_output_root
OUTPUT_ROOT = scene_output_root(PROJECT_ROOT, "lerf", dataset_name)
TEST_ROOT = os.path.join(PROJECT_ROOT, 'datasets', 'Ref-lerf', dataset_name, 'json', 'test_json')
EXAMPLE_ROOT = os.path.join(PROJECT_ROOT, 'outputs', 'lerf', 'caption_refine_example')
SCENE_INFO_ROOT = os.path.join(OUTPUT_ROOT, 'scene_map.json')

print("OUTPUT_ROOT:", OUTPUT_ROOT)
model, processor = load_qwen_pinned(
    vl_model_name, device_map="auto", revision=model_revision
)
model.eval()


def image_content(image):
    item = {"type": "image", "image": image}
    if args.image_max_pixels is not None:
        item["max_pixels"] = args.image_max_pixels
    return item


def raw_has_vague_head(raw_query: str) -> bool:
    return bool(re.match(
        r"^\s*(?:(?:a|an|the)\s+)?"
        r"(?:(?:small|large|round|flat|long|smooth|green|red|white|black|"
        r"brightly\s+colored)\s+)*"
        r"(?:one|thing|item|object|piece|part|area|region|surface)\b",
        raw_query,
        flags=re.IGNORECASE,
    ))


def canonical_has_broad_head(canonical: str) -> bool:
    head = canonical.split(",", 1)[0].lower()
    tokens = re.findall(r"[a-z]+", head)
    if not tokens:
        return False
    return tokens[-1] in {
        "object", "thing", "item", "toy", "container", "utensil",
        "appliance", "machine", "device", "furniture", "food", "surface",
        "structure", "unit", "decoration", "vessel",
    }


def build_rephrase_messages(
    query: str,
    scene_map_json: str,
    image_path: str,
    use_query_image: bool,
):
    content = [
        {
            "type": "text",
            "text": f"scene_map:\n{scene_map_json}\n\nraw_query: \"{query}\"",
        },
    ]
    if use_query_image:
        content.extend([
            {"type": "text", "text": "optional query image:"},
            image_content(image_path),
        ])
    content.append({
        "type": "text",
        "text": (
            "Return the canonical JSON now. Put a concrete category-headed target "
            "noun phrase first; a supported modifier may precede its head noun. "
            "Then give supported target attributes and query-stated relations. "
            "Preserve every discriminative raw-query cue and never output an ID."
        ),
    })
    return [
        {"role": "system", "content": SHARED_QUERY_REPHRASE_SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]


def build_messages(
    scene_map_json: str,
    canonical: str,
    image_path: str,
    use_retrieval_image: bool,
):
    """
    Returns messages for Qwen2.5-VL style chat APIs.
    Insert/attach the image where <image> appears according to your SDK (e.g., image param or content-part).
    """
    content = [
        {
            "type": "text",
            "text": f"scene_map:\n{scene_map_json}\n\ncanonical_query: \"{canonical}\"",
        },
    ]
    if use_retrieval_image:
        content.extend([
            {"type": "text", "text": "optional query image (secondary evidence only):"},
            image_content(image_path),
        ])
    content.append({"type": "text", "text": (
        "Return the matching ID(s) and exact copied scene-map caption(s) as JSON "
        "now. Compare category, attributes, parts, and stated relations directly."
    )})
    return [
        {
            "role": "system",
            "content": (
                RETRIEVAL_SYSTEM_PROMPT_V4
                if use_retrieval_image
                else RETRIEVAL_SYSTEM_PROMPT_V2
            ),
        },
        {"role": "user", "content": content},
    ]


import json
import re
scene_map = json.load(open(SCENE_INFO_ROOT, 'r'))
NODE_BY_ID = {int(node["id"]): node for node in scene_map.get("nodes", [])}
vlm_config = retrieval_config.get("retrieval", {})
if args.retrieval_max_new_tokens is not None:
    vlm_config = {**vlm_config, "max_new_tokens": args.retrieval_max_new_tokens}
rephrase_config = retrieval_config.get("query_rephrase", {})
USE_QUERY_IMAGE = (
    bool(rephrase_config.get("use_query_image", False))
    if args.use_query_image is None
    else args.use_query_image
)
USE_RETRIEVAL_IMAGE = (
    bool(vlm_config.get("use_view_image", True))
    if args.use_retrieval_image is None
    else args.use_retrieval_image
)
ADAPTIVE_RETRIEVAL_IMAGE = bool(
    args.adaptive_retrieval_image
    or (
        args.use_retrieval_image is None
        and vlm_config.get("adaptive_view_image", False)
    )
)
print(
    "QUERY_REPHRASE_MODE:",
    ("query+image" if USE_QUERY_IMAGE else "query-only") if args.use_query_rephrase else "disabled",
    "(config)" if args.use_query_image is None else "(CLI override)",
)
if args.head_filter_scene_map:
    raise RuntimeError("paper-consistent primary retrieval requires the full scene map")
print(
    "RETRIEVAL_MODE:",
    (
        "adaptive-caption+image"
        if USE_RETRIEVAL_IMAGE and ADAPTIVE_RETRIEVAL_IMAGE
        else ("caption+image" if USE_RETRIEVAL_IMAGE else "caption-only")
    ),
    "(config)" if args.use_retrieval_image is None else "(CLI override)",
)


def generate_text(messages, generation_config):
    text = format_qwen_messages(processor, vl_model_name, messages)
    image_inputs, video_inputs, video_kwargs = process_vision_info(
        messages, return_video_kwargs=True
    )
    # qwen_vl_utils emits fps=[] even for image-only messages. Transformers 4
    # ignored it, while Transformers 5 validates fps as a scalar. Omit only
    # this empty, inapplicable video field; real video metadata is untouched.
    if video_inputs is None and video_kwargs.get("fps") == []:
        video_kwargs.pop("fps")
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
        **video_kwargs,
    ).to("cuda")
    generated_ids = model.generate(
        **inputs,
        max_new_tokens=int(generation_config.get("max_new_tokens", 96)),
        do_sample=bool(generation_config.get("do_sample", False)),
        num_beams=int(generation_config.get("num_beams", 1)),
    )
    generated_ids_trimmed = [
        out_ids[len(in_ids):]
        for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    decoded = processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )
    return decoded[0].strip()


def parse_canonical(response: str, raw_query: str) -> str:
    """Parse model output without making semantic quality a precondition."""
    try:
        match = re.search(r"\{.*\}", response, flags=re.DOTALL)
        payload = json.loads(match.group(0)) if match else {}
        canonical = payload.get("canonical", "")
        if isinstance(canonical, str) and canonical.strip():
            canonical = canonical.strip()
            head = canonical.split(",", 1)[0].strip().lower()
            head_tokens = re.findall(r"[a-z]+", head)
            forbidden_first = {"a", "an", "the"}
            forbidden_head = {
                "object", "thing", "item", "area", "region",
                "small", "large", "tiny", "miniature", "round", "flat", "long",
                "smooth", "bright", "brightly", "dark", "red", "green", "blue",
                "yellow", "orange", "purple", "pink", "white", "black", "brown",
                "gray", "grey", "metal", "metallic", "wood", "wooden", "plastic",
                "ceramic", "glossy", "matte", "reflective",
            }
            if (
                "," not in canonical
                or not head_tokens
                or head_tokens[0] in forbidden_first
                or head_tokens[-1] in forbidden_head
            ):
                print(
                    "CANONICAL_VALIDATION_WARNING: "
                    f"nonconforming canonical head retained: {head!r}"
                )
            if canonical.lower() == raw_query.strip().lower():
                print(
                    "CANONICAL_VALIDATION_WARNING: "
                    "canonical query echoed the raw query"
                )
            return canonical
    except (TypeError, ValueError, json.JSONDecodeError):
        pass
    fallback = response.strip() or raw_query.strip()
    print(
        "CANONICAL_VALIDATION_WARNING: malformed canonical JSON; "
        f"retaining fallback text: {fallback!r}"
    )
    return fallback
# print(scene_map)
# input()
### read test refering json file
test_data = []
for json_file in os.listdir(TEST_ROOT):
    print( json_file)
    if not json_file.endswith('.json'):
        continue
    test_json_path = os.path.join(TEST_ROOT, json_file)
    with open(test_json_path, 'r') as f:
        test_data.append(json.load(f))
    print(f"Loaded {len(test_data)} test referring instances from {test_json_path}")

CANONICAL_QUERY_CACHE = None
if args.load_canonical_queries:
    if args.use_query_rephrase:
        raise RuntimeError("--load-canonical-queries requires --no-query-rephrase")
    cache_rows = json.load(open(args.load_canonical_queries, "r"))
    CANONICAL_QUERY_CACHE = {
        (row["query_frame"], row["raw_query"].strip()): row["canonical_query"]
        for row in cache_rows
    }
    if len(CANONICAL_QUERY_CACHE) != len(cache_rows):
        raise RuntimeError("duplicate canonical-query cache keys")
    print("CANONICAL_QUERY_SOURCE: verified-cache")

matched_pack = {}
for view in test_data:
    print("dealing with view:", view['info']['name'])
    content  = view['object']
    per_view_matched = {}
    for obj in content:
        # The segmentation path is retained only as an opaque prediction-output
        # key for the evaluator. It is never included in an MLLM message.
        prediction_relpath = obj['segmentation']
        query = obj['sentence']
        if isinstance(query, list):
            query = query[0] if query else ""
        view_image = os.path.join(os.path.join(PROJECT_ROOT, 'datasets', 'Ref-lerf', dataset_name, 'images'), view['info']['name'])
        public_nodes = [
            {
                "id": node["id"],
                "caption": node.get("caption", ""),
                "position": node.get("position"),
            }
            for node in scene_map.get("nodes", [])
        ]
        should_rephrase = args.use_query_rephrase and (
            not args.adaptive_query_rephrase or raw_has_vague_head(query)
        )
        if CANONICAL_QUERY_CACHE is not None:
            cache_key = (view['info']['name'], query.strip())
            if cache_key not in CANONICAL_QUERY_CACHE:
                raise RuntimeError(f"canonical-query cache miss: {cache_key!r}")
            canonical = CANONICAL_QUERY_CACHE[cache_key]
            print(f"CANONICAL_QUERY_CACHE_HIT: {view['info']['name']}")
        elif should_rephrase:
            rephrase_messages = build_rephrase_messages(
                query,
                json.dumps({"nodes": public_nodes}),
                view_image,
                USE_QUERY_IMAGE,
            )
            with torch.no_grad():
                rephrase_response = generate_text(rephrase_messages, rephrase_config)
            print(f"REPHRASE_RESPONSE: {rephrase_response}")
            canonical = parse_canonical(rephrase_response, query)
        else:
            canonical = query.strip()
        print(f"RAW_QUERY: {query}")
        print(f"CANONICAL_QUERY: {canonical}")

        if args.head_filter_scene_map and not raw_has_vague_head(query):
            canonical_head = canonical.split(",", 1)[0].strip().lower()
            head_tokens = {
                token[:-1] if token.endswith("s") else token
                for token in re.findall(r"[a-z]+", canonical_head)
                if len(token) > 2
            }
            nonbinding_heads = {
                "object", "thing", "item", "stuff", "part", "area", "region",
                "food", "container", "utensil", "furniture", "background",
                "surface",
            }
            if head_tokens and not (head_tokens & nonbinding_heads):
                query_tokens = {
                    token[:-1] if token.endswith("s") else token
                    for token in re.findall(r"[a-z]+", query.lower())
                    if len(token) > 2
                }
                compatible = []
                anchors = []
                for node in public_nodes:
                    node_head = str(node.get("caption", "")).split(",", 1)[0].lower()
                    node_tokens = {
                        token[:-1] if token.endswith("s") else token
                        for token in re.findall(r"[a-z]+", node_head)
                        if len(token) > 2
                    }
                    if head_tokens & node_tokens:
                        compatible.append(node)
                    elif query_tokens & node_tokens:
                        anchors.append(node)
                if compatible:
                    compatible_ids = {int(node["id"]) for node in compatible}
                    public_nodes = compatible + [
                        node for node in anchors if int(node["id"]) not in compatible_ids
                    ]
                    print(
                        "HEAD_FILTER_SCENE_MAP:",
                        f"{len(scene_map.get('nodes', []))} -> {len(public_nodes)} nodes",
                    )
        query_use_retrieval_image = USE_RETRIEVAL_IMAGE and (
            not ADAPTIVE_RETRIEVAL_IMAGE
            or canonical_has_broad_head(canonical)
        )
        print(
            "RETRIEVAL_QUERY_MODE:",
            "caption+image" if query_use_retrieval_image else "caption-only",
        )
        messages = build_messages(
            json.dumps({"nodes": public_nodes}),
            canonical,
            view_image,
            query_use_retrieval_image,
        )


        # Reset peak memory stats before running inference
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        #In Qwen 2.5 VL, frame rate information is also input into the model to align with absolute time.
        # Preparation for inference
        with torch.no_grad():
            s = generate_text(messages, vlm_config)

            # Report peak GPU memory usage
            if torch.cuda.is_available():
                peak_bytes = torch.cuda.max_memory_allocated()
                peak_mib = peak_bytes / (1024 ** 2)
                print(f"Peak GPU memory usage: {peak_mib:.2f} MiB")

            print(f"RETRIEVAL_RESPONSE: {s}")

            found_id = None
            try:
                obj_txt = re.search(r'\{.*\}', s, flags=re.DOTALL).group(0)
                data = json.loads(obj_txt)
                if "id" in data:
                    if isinstance(data["id"], list):
                        found_id = [int(x) for x in data["id"]]
                    else:
                        found_id = [int(data["id"])]
                    returned_caption = data.get("caption")
                    expected_captions = [
                        str(NODE_BY_ID[x].get("caption", ""))
                        for x in found_id
                        if x in NODE_BY_ID
                    ]
                    normalized_returned = (
                        [returned_caption]
                        if isinstance(returned_caption, str)
                        else returned_caption
                    )
                    if (
                        len(expected_captions) != len(found_id)
                        or not isinstance(normalized_returned, list)
                        or normalized_returned != expected_captions
                    ):
                        raise ValueError("ID/caption evidence mismatch")
                    print("RETRIEVAL_VALIDATION: PASS")
            except Exception as exc:
                print(f"RETRIEVAL_VALIDATION: FAIL ({exc})")
                found_id = None

            # A malformed model response must not crash the later mask-rendering
            # pass after all queries have already been evaluated.  An empty ID
            # list renders a deterministic empty prediction, which is honest,
            # leak-free, and lets completeness checks report the failed query.
            if found_id is None:
                print("Warning: retrieval response contained no parseable ID; rendering an empty mask.")
                found_id = []

            print("FOUND_ID:", found_id)
            per_view_matched[prediction_relpath] = found_id
            # input()
    matched_pack[view['info']['name'].split('.')[0]] = per_view_matched

matches_path = os.path.join(OUTPUT_ROOT, f"ref_lerf_matches_{SEED}.json")
with open(matches_path, "w") as f:
    json.dump(matched_pack, f, indent=2)
print(f"Saved retrieval matches to {matches_path}")


def _to_int_ids(seq):
    out = []
    for x in seq:
        if isinstance(x, int):
            out.append(x)
        elif isinstance(x, str):
            m = re.search(r'(\d+)$', x)
            if m:
                out.append(int(m.group(1)))
    return out

# Release GPU resources used above (models, tensors, caches)
try:
    # Move model to CPU (if possible) and delete refs
    try:
        model.cpu()
    except Exception:
        pass
    try:
        model.to("cpu")
    except Exception:
        pass
    finally:
        try:
            del model
        except Exception:
            pass

    # Delete processor and any residual tensors
    for _name in ("processor", "inputs", "outputs"):
        try:
            del globals()[_name]
        except Exception:
            pass

    _gc.collect()

    if torch.cuda.is_available():
        torch.cuda.synchronize()
        for _i in range(torch.cuda.device_count()):
            torch.cuda.set_device(_i)
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
except Exception:
    pass


import os
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
print("PROJECT_ROOT:", PROJECT_ROOT)

import shutil
import sys

from typing import Any, Dict, List, Optional, Tuple

import cv2
import time
import numpy as np
from tqdm import tqdm, trange
import imageio
from scipy.interpolate import make_interp_spline
import matplotlib.pyplot as plt
from IPython.display import Image, Video

import torch
# from osprey_inference import Osprey
sys.path.insert(0, PROJECT_ROOT)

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
import os
import gc
import imageio
import re
import gc as _gc

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# # Load Osprey model
# osprey_ = Osprey(model_path='../../Osprey/demo/checkpoints/Osprey-7b')

dataset_name = sys.argv[1]

OUTPUT_ROOT = scene_output_root(PROJECT_ROOT, "lerf", dataset_name)
print("OUTPUT_ROOT:", OUTPUT_ROOT)

model_path = OUTPUT_ROOT
update_config(os.path.join(model_path, 'config.yaml'))

# Load data
print(cfg.data)
print(os.path.isdir(cfg.data['source_path']))
data_pack = DataPack(cfg.data, cfg.model.white_background)
tr_cams = data_pack.get_train_cameras()

# Load model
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


os.makedirs("example_"+dataset_name, exist_ok=True)
# print(voxel_model.vox_size.max()/voxel_model.vox_size.min())
# input()
with torch.no_grad():
    
    # Compute voxel pooling
    pooling_pack = voxel_model.pooling_to_rate(tr_cams, max_rate=0.0)
    # pooling_pack = voxel_model.pooling_to_level(max_level=13)
    vox_center = pooling_pack['vox_center']
    invmap = pooling_pack['invmap']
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
    # print(vox_center.shape)
    feat_volume.load_from_previous(os.path.join(OUTPUT_ROOT, "feats/feature_volume_base.pt"))
feature = feat_volume.feature.nan_to_num_()
groups = feat_volume.groups
weight = feat_volume.center_weight
labels = torch.zeros((len(vox_center), 3), dtype=torch.float16, device='cuda')


# Assign labels based on groups
# time_start = time.time()
# Extract centers of objects in groups.objects
object_centers = torch.cat([obj['center'].unsqueeze(0) for obj in groups.objects.values()],0).float()

# Calculate the new positions of voxels
new_voxel_positions = (feature / weight.clamp_min(1e-20)).float().cuda()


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

# Find the nearest object center for each new position
labels = _chunked_argmin_squared_cdist(new_voxel_positions, object_centers)
# ids = object_ids[labels.long()]
ids = torch.tensor(list(groups.objects.keys()), device='cuda')[labels.long()]

# Assign id 0 to voxels whose smallest distance to object centers is larger than 10 * finest_voxel_size
# ids[distances.min(dim=1).values > 10 * finest_vox_size] = 0
mask_zero = (feature == 0).all(dim=1)
ids[mask_zero] = 0

ids_path = os.path.join(OUTPUT_ROOT, "voxel_ids.pt")
if os.path.isfile(ids_path):
    print(f"Loading voxel IDs from {ids_path}")
    ids = torch.load(ids_path, map_location=device)
else:
    print("no ids file found, generating new ids")


torch.manual_seed(9453)
colors = torch.rand((16384, 3)).half().cuda()
colors[0]*=0

labels = colors[ids.long()]


# just make sure the features are correctly loaded by running some inference for some views
with torch.no_grad():
    palette = (ids[invmap].cpu())
    for cam in tr_cams[:]:
        # print(list(matched_pack.keys()))
        # input()
        if cam.image_name not in list(matched_pack.keys()):
            continue
        # print(match_pack[cam.image_name].keys())
        print(cam.image_name)
        for prediction_relpath in list(matched_pack[cam.image_name].keys()):
            matched_ids = matched_pack[cam.image_name][prediction_relpath]
            # matched_ids = _to_int_ids(matched_ids)

            render_pkg = voxel_model.render(cam, output_depth=True, output_T=True, ss=1)
            seg_vox_id = render_pkg['hit_vox_id'].cpu().numpy()           # H×W
            img_t = cam.image.cpu()                                        # 3×H×W
            img_np = im_tensor2np(img_t).astype(np.uint8)                  # H×W×3 RGB

            # prepare full‐res mask and objects
            # unique_ids = np.unique(seg_vox_id)
            seg_vox_id = render_pkg['hit_vox_id'].cpu()
            HW = seg_vox_id.shape       
            
            seg_map = palette[seg_vox_id.view(-1)].view(HW[0], HW[1])
            # set voxels with id -1 to black
            mask = (seg_vox_id == -1)
            seg_map[mask] *= 0
            # Keep only matched_ids as foreground; set others to 0 (black)
            # Normalize matched_ids to a list of positive ints (empty if invalid/ambiguous)
            if isinstance(matched_ids, int):
                matched_ids = [] if matched_ids < 0 else [matched_ids]
                allowed = torch.tensor(matched_ids, dtype=seg_map.dtype, device=seg_map.device)
                keep_mask = torch.isin(seg_map, allowed)
                seg_map[~keep_mask] = 0
            elif not matched_ids:
                seg_map.zero_()
            else:
                allowed = torch.tensor(matched_ids, dtype=seg_map.dtype, device=seg_map.device)
                keep_mask = torch.isin(seg_map, allowed)
                seg_map[~keep_mask] = 0
            # Save binary mask: directory = number from cam.image_name, filename = query
            frame_nums = re.findall(r'\d+', cam.image_name)
            frame_dir = frame_nums[-1] if frame_nums else '0'
            out_dir = os.path.join(OUTPUT_ROOT, 'ref_lerf_ours_masks_'+str(SEED))
            os.makedirs(out_dir, exist_ok=True)
            # print(out_dir)
            # input()

            binary_mask = (seg_map != 0).to(torch.uint8).mul_(255).cpu().numpy()
            benchmark_image_path = os.path.join(
                PROJECT_ROOT, "datasets", "Ref-lerf", dataset_name,
                "images", f"{cam.image_name}.jpg",
            )
            benchmark_image = cv2.imread(benchmark_image_path, cv2.IMREAD_COLOR)
            if benchmark_image is None:
                raise FileNotFoundError(f"Missing Ref-LERF image: {benchmark_image_path}")
            target_h, target_w = benchmark_image.shape[:2]
            if binary_mask.shape != (target_h, target_w):
                if binary_mask.shape[0] < target_h or binary_mask.shape[1] < target_w:
                    raise ValueError(
                        f"Prediction {binary_mask.shape} is smaller than benchmark "
                        f"shape {(target_h, target_w)} for {cam.image_name}"
                    )
                # Some copied LERF RGB frames contain a one-pixel right/bottom
                # rounding artifact. Align to the official Ref-LERF image by
                # removing only those excess edge pixels; never interpolate masks.
                binary_mask = binary_mask[:target_h, :target_w]
            # image_name = gt_image_name.split('.')[0].split('_')[-1] + ori_query  # remove file extension
            prediction_name = prediction_relpath.split('.')[0].split('_')[-1].replace("/", "")
            imageio.imwrite(os.path.join(out_dir, f"{prediction_name}.png"), binary_mask)
