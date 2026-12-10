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
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
print("PROJECT_ROOT:", PROJECT_ROOT)

import sys
import shutil
import re

from qwen_models import (
    QWEN35_REVISIONS, format_qwen_messages, load_qwen_pinned, resolve_qwen_revision,
)
from qwen_vl_utils import process_vision_info
import torch
import cv2
import numpy as np
import yaml
from language_prompts import CANONICAL_CAPTION_SYSTEM_PROMPT
# ---- Refinement helpers ----
_BANNED = {"object", "thing", "item", "stuff", "unknown", "something"}
_REL_HINTS = (" on ", " in ", " inside ", " attached to ", " under ", " over ", " against ", " atop ", " between ", " covering ")
def _trim_words(s: str, n: int = 12) -> str:
    toks = re.findall(r"\S+", s.strip())
    return " ".join(toks[:n])

def _is_vague(s: str) -> bool:
    s0 = (s.strip().split() or [""])[0].lower().strip(",.")
    has_rel = any(h in (" " + s.lower() + " ") for h in _REL_HINTS)
    return (s0 in _BANNED) or (len(s.split()) <= 3 and not has_rel)

def _clean_caption(s: str, max_words: int = 12) -> str:
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"^assistant:\s*", "", s, flags=re.I)
    toks = s.split()
    if toks and toks[0].lower().strip(",.") in _BANNED and len(toks) > 1:
        s = " ".join(toks[1:])
    s = _trim_words(s, max_words)
    s = re.sub(r"\s+,", ",", s)
    s = re.sub(r"\s+\.", ".", s)
    return s

import random
SEED = int(sys.argv[3]) if len(sys.argv) > 3 else int(os.environ.get("DAM_SEED", "2026"))


random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)



dataset_name = sys.argv[1]
downstream_path = os.path.join(PROJECT_ROOT, "cfg", "lerf", "downstream.yaml")
with open(downstream_path, "r") as f:
    reasoning_config = (yaml.safe_load(f) or {}).get("reasoning", {})
vl_model_name = (sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] not in ("", "None") else os.environ.get("QWEN_VL_MODEL", reasoning_config.get("model", "Qwen/Qwen3-VL-8B-Instruct")))
data_source = (sys.argv[4] if len(sys.argv) > 4 else "lerf")

from output_paths import scene_output_root
OUTPUT_ROOT = scene_output_root(PROJECT_ROOT, data_source, dataset_name)
EXAMPLE_ROOT = os.path.join(PROJECT_ROOT, 'assets', 'caption_refine_example')
print("OUTPUT_ROOT:", OUTPUT_ROOT)
# default: Load the model on the available device(s)

model_revision = resolve_qwen_revision(vl_model_name, os.environ.get("VL_MODEL_REVISION"), reasoning_config)
print("VLM_REVISION:", model_revision or "unpinned")
model, processor = load_qwen_pinned(
    vl_model_name, device_map="auto", revision=model_revision
)
model.eval()
# The default range for the number of visual tokens per image in the model is 4-16384.
# You can set min_pixels and max_pixels according to your needs, such as a token range of 256-1280, to balance performance and cost.
# min_pixels = 256*28*28
# max_pixels = 1280*28*28
# processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct", min_pixels=min_pixels, max_pixels=max_pixels)
# def create_example_prompts(example_id):
#     return {"type": "text", "text": "{}:".format(example_id)},{ "type": "video",
#                     "video": examples[example_id]['object_video_path'],
#                     "max_pixels": 1000 * 1000,
#                     "fps": 1.0,},{"type": "text", "text": "masked-highlight frames:"},{
#                     "type": "video",
#                     "video": examples[example_id]['object_masked_video_path'],
#                     "max_pixels": 1000 * 1000,
#                     "fps": 1.0,
#                 }, {"type": "text", "text": "Original Caption: {}".format(examples[example_id]['dam_caption'])}, {"type": "text", "text": "Refined Caption: {}".format(examples[example_id]['refined_caption'])}



import time
time_start = time.time()
examples = {}
for example_id in os.listdir(EXAMPLE_ROOT):
    example_path = os.path.join(EXAMPLE_ROOT, example_id)
    if not os.path.isdir(example_path):
        continue
    with open(os.path.join(example_path, 'dam_caption.txt'), 'r') as f:
        dam_caption = f.read().strip()
    with open(os.path.join(example_path, 'refined_caption.txt'), 'r') as f:
        refined_caption = f.read().strip()
    object_video_path = os.path.join(example_path, 'topk_image.mp4')
    object_masked_video_path = os.path.join(example_path, 'topk_masked_video.mp4')
    examples[example_id] = {
        'dam_caption': dam_caption,
        'refined_caption': refined_caption,
        'object_video_path': object_video_path,
        'object_masked_video_path': object_masked_video_path
    }
def create_example_prompts(example_id):
    e = examples[example_id]
    return [
        {"type": "text", "text": f"{example_id}:"},
        # {
        #     "type": "video",
        #     "video": e["object_video_path"],
        #     "max_pixels": 360 * 420,
        #     "fps": 1.0,
        # },
        {"type": "text", "text": "masked-highlight frames:"},
        {
            "type": "video",
            "video": e["object_masked_video_path"],
            "max_pixels": 512 * 512,
            "fps": 1.0,
        },
        {"type": "text", "text": f"Original Caption: {e['dam_caption']}"},
        {"type": "text", "text": f"Refined Caption: {e['refined_caption']}"},
    ]
refined_captions_dir = os.path.join(OUTPUT_ROOT, 'qwen_refined_captions')
if os.path.exists(refined_captions_dir):
    shutil.rmtree(refined_captions_dir)
os.makedirs(refined_captions_dir, exist_ok=True)
for object_id in os.listdir(os.path.join(OUTPUT_ROOT, 'full_videos')):
    if not os.path.isdir(os.path.join(OUTPUT_ROOT, 'full_videos', object_id)):
        continue
    video_path = os.path.join(OUTPUT_ROOT, 'full_videos', object_id, 'topk_image.mp4')
    mask_path = os.path.join(OUTPUT_ROOT, 'full_videos', object_id, 'topk_mask.mp4')
    # Create a masked video from the RGB video and its corresponding mask video
    out_dir = os.path.join(OUTPUT_ROOT, 'full_videos', object_id)
    masked_out_path = os.path.join(out_dir, 'topk_masked_video.mp4')
    masked_crop_out_path = os.path.join(out_dir, 'topk_masked_crop_video.mp4')

    cap_img = cv2.VideoCapture(video_path)
    cap_msk = cv2.VideoCapture(mask_path)

    if not cap_img.isOpened() or not cap_msk.isOpened():
        if cap_img.isOpened():
            cap_img.release()
        if cap_msk.isOpened():
            cap_msk.release()
        print(f"Could not open video or mask for object {object_id}, skipping.")
        continue

    fps = cap_img.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap_img.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap_img.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(masked_out_path, fourcc, fps, (w, h))
    crop_size = 512
    crop_writer = cv2.VideoWriter(
        masked_crop_out_path, fourcc, fps, (crop_size, crop_size)
    )

    while True:
        ret_i, frame = cap_img.read()
        ret_m, mask_frame = cap_msk.read()
        if not ret_i or not ret_m:
            break

        if frame.shape[1] != w or frame.shape[0] != h:
            frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_LINEAR)

        if mask_frame.shape[1] != w or mask_frame.shape[0] != h:
            mask_frame = cv2.resize(mask_frame, (w, h), interpolation=cv2.INTER_NEAREST)

        if len(mask_frame.shape) == 3:
            mask_gray = cv2.cvtColor(mask_frame, cv2.COLOR_BGR2GRAY)
        else:
            mask_gray = mask_frame

        _, mask_bin = cv2.threshold(mask_gray, 127, 255, cv2.THRESH_BINARY)
        inv_mask = cv2.bitwise_not(mask_bin)
        fg = cv2.bitwise_and(frame, frame, mask=mask_bin)
        bg = cv2.bitwise_and(frame, frame, mask=inv_mask)
        bg = (bg.astype(np.float32) * 0.3).astype(np.uint8)
        masked = cv2.add(fg, bg)
        # Draw a red point at the pixel inside the largest component nearest to its centroid
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask_bin, connectivity=8)
        if num_labels > 1:
            largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
            ys, xs = np.where(labels == largest_label)
            if ys.size:
                cx, cy = centroids[largest_label]  # (x, y) in float; returned as (cx, cy)
                d2 = (xs - cx) ** 2 + (ys - cy) ** 2
                idx = int(np.argmin(d2))
                px, py = int(xs[idx]), int(ys[idx])
                cc_area = int(stats[largest_label, cv2.CC_STAT_AREA])
                # radius = int(max(6, np.sqrt(cc_area / (20.0 * np.pi))))
                radius = int(max(min(6, np.sqrt(cc_area / (20.0 * np.pi))),3))
                cv2.circle(masked, (px, py), radius + 2, (255, 255, 255), 2)  # outer white ring for contrast
                cv2.circle(masked, (px, py), radius, (0, 0, 255), -1)        # filled red dot
        writer.write(masked)
        ys_all, xs_all = np.where(mask_bin > 0)
        if ys_all.size:
            x0, x1 = int(xs_all.min()), int(xs_all.max()) + 1
            y0, y1 = int(ys_all.min()), int(ys_all.max()) + 1
            box_w, box_h = x1 - x0, y1 - y0
            side = max(box_w, box_h, 96)
            side = int(round(side * 1.35))
            cx = (x0 + x1) // 2
            cy = (y0 + y1) // 2
            crop_x0 = max(0, min(w - side, cx - side // 2))
            crop_y0 = max(0, min(h - side, cy - side // 2))
            crop_x1 = min(w, crop_x0 + side)
            crop_y1 = min(h, crop_y0 + side)
            crop = masked[crop_y0:crop_y1, crop_x0:crop_x1]
            crop = cv2.resize(
                crop, (crop_size, crop_size), interpolation=cv2.INTER_LINEAR
            )
            crop_writer.write(crop)

    cap_img.release()
    cap_msk.release()
    writer.release()
    crop_writer.release()
    # continue
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Could not open video for object {object_id}, skipping.")
        continue

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    if frame_count <= 1:
        print(f"Skipping object {object_id}: only {frame_count} frame(s).")
        continue
    print(f"Processing object {object_id}...")
    identifier = object_id.split('_')[1]  # Extract the identifier from the folder name

    # Load the object's existing caption from all_captions_dam/object_{identifier}_caption.txt
    captions_dam_dir = os.path.join(OUTPUT_ROOT, 'all_captions_dam')
    dam_caption_path = os.path.join(captions_dam_dir, f"object_{identifier}_caption.txt")

    object_caption = ""
    if os.path.exists(dam_caption_path):
        try:
            with open(dam_caption_path, 'r') as f:
                object_caption = f.read().strip()
        except Exception as e:
            print(f"Failed to read caption for {object_id} at {dam_caption_path}: {e}")
    else:
        print(f"Caption file not found for {object_id}: {dam_caption_path}")
    print(object_caption)
    # input()
    # continue


    # {"type": "text", "text": "this video describes something in a 3D scene.\
    #             the left hand side is the whole content of RGB videos,\
    #             and the right hand side is the masked RGB videos masked by the object's binary mask.\
    #             please focus on the right hand side, which is the object of interest.\
    #             the thing might be a single object or multiple objects.\
    #             or even part of an object.\
    #             Please precisely describe this thing (what kind of object, its color or feature)\
    #              within 10 words. "}

    # {
    #                 "type": "video",
    #                 "video": os.path.join(OUTPUT_ROOT, 'full_videos', object_id, "topk_masked_video.mp4"),
    #                 "max_pixels": 360 * 420,
    #                 "fps": 1.0,
    #             },
    # print([create_example_prompts(example_id) for example_id in examples.keys()])
    # messages = [
    #     {
    #         "role": "user",
    #         "content": [
    #             {"type": "text", "text": "Task: Refine the given caption so it correctly describes ONLY the highlighted region (see masked frames) in natural language that is easy to match against open-vocabulary queries. \
    #             Instructions: \
    #             - Use evidence from BOTH the original (context) frames and the masked-highlight frames.\
    #             - Start with the SUBJECT, then a view-independent placement (e.g., 'on a plate', 'inside a pouch', 'on a shelf'), or say if it is part of any larger object.\
    #             - Prefer generic but discriminative nouns users actually query for (e.g., 'gummy candy', 'cookie', 'teddy bear'); include character/brand only if clearly visible.\
    #             - If the DAM caption is wrong or too specific, correct/simplify it; if it’s right, keep it but improve alignment to common queries.\
    #             - If the mask is tiny/noisy or marks background, write: 'Masked region is not a valid object: <what it is>.'\
    #             - Do NOT mention camera/view directions.\
    #              I will provide several examples for your reference."},

                 

    #         ] + [create_example_prompts(example_id) for example_id in examples.keys()] + [
    #             {"type": "text", "text": "Now, please refine the caption for the following video."},
    #             {
    #                 "type": "video",
    #                 "video": os.path.join(OUTPUT_ROOT, 'full_videos', object_id, "topk_image.mp4"),
    #                 "max_pixels": 360 * 420,
    #                 "fps": 1.0,
    #             },
    #             {
    #                 "type": "video",
    #                 "video": os.path.join(OUTPUT_ROOT, 'full_videos', object_id, "topk_masked_video.mp4"),
    #                 "max_pixels": 360 * 420,
    #                 "fps": 1.0,
    #             },
    #             {"type": "text", "text": "Original Caption: {}".format(object_caption)},
    #             {"type": "text", "text": "Refined Caption:"},
    #         ],
    #     }
    # ]

    # add few-shot examples
    # for example_id in examples.keys():
    #     content.extend(create_example_prompts(example_id))

    # now add the target pair
    content = [
    # 1) Short task reminder
    {"type": "text", "text":
     "Task: Rewrite the caption to describe ONLY the masked region in the video."},

    # 2) Original caption (so Qwen knows what it’s refining)
    {"type": "text", "text": f"Original caption (from DAM): {object_caption}"},
    # {"type": "text", "text": f"Original caption (from DAM): None, please rely on visual evidence only."},

    # 3) Masked video input
    {"type": "text", "text": "Masked-highlight video (red mark on region; outside is darkened):"},
    {
        "type": "video",
        "video": os.path.join(OUTPUT_ROOT, "full_videos", object_id, "topk_masked_video.mp4"),
        "max_pixels": 768 * 768,   # bump if you can; helps with printed text/graphics
        "fps": 1.0,                # optional: increases chance of a sharp printed-frame
    },
    {"type": "text", "text":
     "Enlarged crop of the same predicted mask (use this for small/thin subject detail):"},
    {
        "type": "video",
        "video": os.path.join(
            OUTPUT_ROOT, "full_videos", object_id, "topk_masked_crop_video.mp4"
        ),
        "max_pixels": 512 * 512,
        "fps": 1.0,
    },

    # 4) Final constraints placed RIGHT BEFORE generation (concise!)
    {"type": "text", "text": (
        "Output rules:\n"
        "• The highlighted mask is the only subject; never name an unmasked neighbor as the subject.\n"
        "• Start with the most specific supported common noun; use a useful superclass when uncertain.\n"
        "• Keep only visible discriminative evidence. Omit unsupported fields; do not fill a detail quota.\n"
        "• Use part-of only for a visibly attached intrinsic component.\n"
        "• A small, thin, occluded, or part-level mask is still valid when the enlarged crop shows coherent physical content.\n"
        "• Preserve legible text, otherwise describe graphics neutrally without guessing identity.\n"
        "• View-independent wording only; do not mention the red mark.\n"
        "• ONE comma-separated line, 4–18 words, no period."
    )},

    # 5) The generation cue
    {"type": "text", "text": f"Original caption (from DAM): {object_caption}"},
    {"type": "text", "text": "Refined caption:"},
]

    messages = [{"role": "system", "content": CANONICAL_CAPTION_SYSTEM_PROMPT},
        {"role": "user", "content": content}]

    # Reset peak memory stats before running inference
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    #In Qwen 2.5 VL, frame rate information is also input into the model to align with absolute time.
    # Preparation for inference
    with torch.no_grad():
        def sanitize_video_kwargs(vkw):
            vkw = dict(vkw)  # shallow copy

            # ---- Remove any fps-like knobs coming from helpers ----
            for key in ("fps", "video_fps", "fps_list", "frame_rate"):
                vkw.pop(key, None)

            # ---- Ensure scalars for fields Qwen3-VL expects as scalars ----
            if isinstance(vkw.get("num_frames"), (list, tuple)):
                vkw["num_frames"] = int(vkw["num_frames"][0])

            if isinstance(vkw.get("video_strategy"), (list, tuple)):
                vkw["video_strategy"] = vkw["video_strategy"][0]

            return vkw

        text = format_qwen_messages(processor, vl_model_name, messages)
        # print("Input text:", text)
        # input()
        image_inputs, video_inputs, video_kwargs = process_vision_info(messages, return_video_kwargs=True)
        # print(video_inputs)
        video_kwargs = sanitize_video_kwargs(video_kwargs)

        # Optionally, be explicit about sampling policy:
        # video_kwargs.setdefault("num_frames", 16)        # pick what you need
        # video_kwargs.setdefault("video_strategy", "uniform")
        video_kwargs.pop("num_frames", None)
        if vl_model_name in QWEN35_REVISIONS and video_inputs is not None:
            # The comparison treats each sampled clip as a 2 fps sequence.
            # The 3.5 processor derives timestamps from per-clip metadata.
            clips = video_inputs
            if not isinstance(clips, (list, tuple)) and getattr(clips, "ndim", None) != 5:
                clips = [clips]
            video_kwargs["video_metadata"] = [
                {
                    "total_num_frames": len(clip),
                    "fps": 2.0,
                    "frames_indices": list(range(len(clip))),
                } for clip in clips
            ]

        inputs = processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            fps=2,
            padding=True,
            return_tensors="pt",
            **video_kwargs,
        )
        inputs = inputs.to("cuda")
        # print(inputs)
        # input()

        # Inference
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=int(reasoning_config.get("max_new_tokens", 512)),
            do_sample=bool(reasoning_config.get("do_sample", False)),
            num_beams=int(reasoning_config.get("num_beams", 1)),
        )

        # Report peak GPU memory usage
        if torch.cuda.is_available():
            peak_bytes = torch.cuda.max_memory_allocated()
            peak_mib = peak_bytes / (1024 ** 2)
            print(f"Peak GPU memory usage: {peak_mib:.2f} MiB")

        generated_ids_trimmed = [
            out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output_text = processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        print(output_text)

        # Clean and enforce specificity
        output_text = [ _clean_caption(c, max_words=50) for c in output_text ]

        # input()
        # Create a captions directory if it doesn't exist
        # captions_dir = os.path.join(OUTPUT_ROOT, 'qwen_refined_captions')

        # # Define the path for this object's caption file
        caption_file = os.path.join(refined_captions_dir, f"{object_id}.txt")

        # Save the generated captions
        with open(caption_file, 'w') as f:
            for caption in output_text:
                f.write(caption + "\n")

        # input()

        # print(f"Saved captions to {caption_file}")
# After the for-loop, aggregate all individual caption files into one file
time_end = time.time()
print(f"Total time taken: {time_end - time_start:.2f} seconds")
# captions_dir = os.path.join(OUTPUT_ROOT, 'qwen_captions')
# import shutil
import re
# if os.path.exists(captions_dir):
#     shutil.rmtree(captions_dir)
#     os.makedirs(captions_dir)
combined_file = os.path.join(refined_captions_dir, 'all_captions.txt')

with open(combined_file, 'w') as cf:
    for fname in sorted(os.listdir(refined_captions_dir)):
        if not fname.endswith('.txt') or fname == 'all_captions.txt':
            continue
        identifier = os.path.splitext(fname)[0]
        with open(os.path.join(refined_captions_dir, fname)) as f:
            caption = f.readline().strip()
        cf.write(f"{identifier}: {caption}\n")

print(f"Saved all captions in one file to {combined_file}")
