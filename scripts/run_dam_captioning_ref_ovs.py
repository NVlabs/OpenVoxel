# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

import sys
from importlib.util import find_spec

# The pinned DAM uses Transformers 4.x APIs. Load its private packages in this process.
dam_deps = find_spec("openvoxel_dam_dependencies")
if dam_deps is not None:
    sys.path.insert(0, next(iter(dam_deps.submodule_search_locations)))

import time
import numpy as np
import torch
from PIL import Image
import cv2
import os
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
print("PROJECT_ROOT:", PROJECT_ROOT)
import argparse
import tempfile
import yaml

# Import DAM and disable torch init to speed up model loading (no effect on results)
from dam import DescribeAnythingModel, disable_torch_init
from language_prompts import DAM_REGION_CAPTION_PROMPT, DAM_REGION_CAPTION_PROMPT_NO_ICL


# query = 'If the mask is noisy, just answer "unknown".  Video: <image><image><image><image><image><image><image><image>\n \
# You can only answer shortly within five words. \
# Given the frames above, \
# describe the object in the masked region that is consistently appearing in different frames.\n \
# you can only describe what kind of object it is.\n \
# DO NOT include anything about the sequence \n \
# If the mask is noisy, just answer "unknown". \
# If you are not sure, just answer "unknown". \
# What is this?\
# And where is this object?'
import random




# query = 'Video: <image><image><image><image><image><image><image><image>\n \
# Given the frames above, \
# What is the object in the masked region that is consistently appearing in different frames?\
# If it is belong to the background, just shortly describe it.\
# What class is this object?\
# give a clear describe of this object start with its subject noun.\
# Focus on the region where mask indicates only.\
# only answer within 10 words'

query = DAM_REGION_CAPTION_PROMPT


def add_contour(img, mask, color=(1.0, 1.0, 1.0)):
    img = img.copy()
    mask = (mask.astype(np.uint8)) * 255
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(img, contours, -1, color, thickness=6)
    return img

def describe_video(video_path, mask_all=None):
    """
    Given the uploaded video file and the annotated first frame,
    extract frames from the video, use SAM2 to propagate the mask from the first frame,
    and call DAM to get the description for the video.
    """
    # Create a temporary directory to save extracted video frames
    temp_dir = tempfile.mkdtemp()
    cap = cv2.VideoCapture(video_path)
    frame_paths = []
    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_path = os.path.join(temp_dir, f"{frame_count:04d}.jpg")
        cv2.imwrite(frame_path, frame)
        frame_paths.append(frame_path)
        frame_count += 1
    cap.release()

    if frame_count == 0:
        raise gr.Error("No frames were extracted from the video.")

    

        # Load the provided mask video and convert each frame to the same binary-mask format
        # Load the provided mask video and convert each frame to binary-mask format
    cap_mask = cv2.VideoCapture(mask_all)
    masks = []
    while True:
        ret_m, frame_m = cap_mask.read()
        if not ret_m:
            break
        # Convert to grayscale and threshold to binary
        gray = cv2.cvtColor(frame_m, cv2.COLOR_BGR2GRAY)
        mask_bin = gray > 127
        masks.append(mask_bin)
    cap_mask.release()
    # Find frames with non-empty masks
    non_empty_mask_indices = [i for i, mask in enumerate(masks) if np.any(mask)]
    
    if not non_empty_mask_indices:
        raise gr.Error("No frames with non-empty masks were found.")
    
    # Uniformly sample 8 frames from those with non-empty masks
    # print(len(non_empty_mask_indices), "frames with non-empty masks found.")
    if len(non_empty_mask_indices) <= 8:
        selected_indices = non_empty_mask_indices.copy()
        if len(selected_indices) < 8:
            pad_count = 8 - len(selected_indices)
            # Evidence padding is deterministic; experiment seeds control DAM
            # decoding, not which visual evidence the model receives.
            pad_indices = [
                selected_indices[i % len(selected_indices)]
                for i in range(pad_count)
            ]
            selected_indices.extend(pad_indices)
    else:
        selected_indices = np.linspace(0, len(non_empty_mask_indices)-1, 8, dtype=int)
        selected_indices = [non_empty_mask_indices[i] for i in selected_indices]
    
    selected_frame_paths = [frame_paths[i] for i in selected_indices]
    selected_masks = [masks[i] for i in selected_indices]
    print(
        "DAM_SELECTED_VIDEO_INDICES:",
        selected_indices,
        "unique=",
        len(set(selected_indices)),
    )
    processed_images = [Image.open(fp).convert("RGB") for fp in selected_frame_paths]
    processed_masks = [Image.fromarray((m.squeeze() * 255).astype(np.uint8)) for m in selected_masks]

    # For visualization, draw the contour on the first selected frame
    first_frame_np = np.asarray(processed_images[0]).astype(float) / 255.0
    mask_np = np.asarray(processed_masks[0])[..., 0] / 255.0

    # Use fixed white color for contour
    color_rgb = (1.0, 1.0, 1.0)  # White color
    first_frame_with_contour_np = add_contour(first_frame_np, mask_np, color=color_rgb)
    output_frame = Image.fromarray((first_frame_with_contour_np * 255).astype(np.uint8))

    # text = ""
    # Yield the initial outputs: annotated (first) frame with contour and an empty description
    # yield output_frame, text

    # Call DAM to generate a description; streaming tokens are yielded progressively
    text = dam.get_description(
            processed_images,
            processed_masks,
            query,
            streaming=False,
            temperature=args_cli.temperature,
            top_p=args_cli.top_p,
            num_beams=args_cli.num_beams,
            no_repeat_ngram_size=args_cli.no_repeat_ngram_size,
            repetition_penalty=args_cli.repetition_penalty,
            max_new_tokens=128)
        # text += token
    # print(text)
    return text

    # yield output_frame, text



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Describe Anything Video Demo")
    parser.add_argument("--server_addr", "--host", type=str, default="127.0.0.1", help="Server address to listen on.")
    parser.add_argument("--server_port", "--port", type=int, default=7860, help="Port to listen on.")
    parser.add_argument("--model-path", type=str, default=None, help="Path to the DAM model checkpoint")
    parser.add_argument(
        "--model-revision",
        default=None,
        help="Override the shared pinned DAM Hub revision.",
    )
    parser.add_argument("--prompt-mode", type=str, default=None, help="Prompt mode")
    parser.add_argument("--conv-mode", type=str, default=None, help="Conversation mode")
    parser.add_argument("--temperature", type=float, default=None, help="Sampling temperature")
    parser.add_argument("--top_p", type=float, default=None, help="Top-p for sampling")
    parser.add_argument("--num-beams", type=int, default=None, help="Deterministic beam-search width")
    parser.add_argument(
        "--no-repeat-ngram-size",
        type=int,
        default=None,
        help="Forbid repeating n-grams of this size during deterministic caption decoding",
    )
    parser.add_argument(
        "--repetition-penalty",
        type=float,
        default=None,
        help="Deterministic repetition penalty used by DAM generation",
    )
    parser.add_argument("--dataset_name", type=str, required=True, help="Dataset name")
    parser.add_argument(
        "--prompt-variant",
        choices=("shared_icl", "no_icl"),
        default=None,
        help="Override the shared region-caption prompt variant.",
    )
    parser.add_argument("--seed", type=str, default="9453", help="Random seed")
    parser.add_argument("--data_source", type=str, default="lerf", help="Data source, e.g., lerf or 3d_ovs")
    args_cli = parser.parse_args()
    downstream_path = os.path.join(PROJECT_ROOT, "cfg", "lerf", "downstream.yaml")
    with open(downstream_path, "r") as f:
        dam_config = (yaml.safe_load(f) or {}).get("captioning", {})
    args_cli.prompt_variant = (
        args_cli.prompt_variant
        or dam_config.get("prompt_variant", "no_icl")
    )
    query = (
        DAM_REGION_CAPTION_PROMPT_NO_ICL
        if args_cli.prompt_variant == "no_icl"
        else DAM_REGION_CAPTION_PROMPT
    )
    args_cli.model_path = args_cli.model_path or dam_config.get("model_path", "nvidia/DAM-3B-Video")
    args_cli.model_revision = (
        args_cli.model_revision or dam_config.get("model_revision")
    )
    args_cli.prompt_mode = args_cli.prompt_mode or dam_config.get("prompt_mode", "focal_prompt")
    args_cli.conv_mode = args_cli.conv_mode or dam_config.get("conv_mode", "v1")
    if args_cli.temperature is None:
        args_cli.temperature = float(dam_config.get("temperature", 0.2))
    if args_cli.top_p is None:
        args_cli.top_p = float(dam_config.get("top_p", 0.5))
    if args_cli.num_beams is None:
        args_cli.num_beams = int(dam_config.get("num_beams", 1))
    if args_cli.no_repeat_ngram_size is None:
        args_cli.no_repeat_ngram_size = int(dam_config.get("no_repeat_ngram_size", 0))
    if args_cli.repetition_penalty is None:
        args_cli.repetition_penalty = float(dam_config.get("repetition_penalty", 1.0))
    if args_cli.num_beams < 1:
        raise ValueError("--num-beams must be at least 1")
    if args_cli.no_repeat_ngram_size < 0:
        raise ValueError("--no-repeat-ngram-size must be non-negative")
    if args_cli.repetition_penalty <= 0:
        raise ValueError("--repetition-penalty must be positive")
    print(
        "DAM_POLICY:",
        f"prompt_variant={args_cli.prompt_variant}",
        f"model_revision={args_cli.model_revision}",
        f"temperature={args_cli.temperature}",
        f"top_p={args_cli.top_p}",
        f"num_beams={args_cli.num_beams}",
    )

    SEED = int(args_cli.seed)
    data_source = args_cli.data_source
    time_all_start = time.time()

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)
        torch.cuda.reset_peak_memory_stats()

    dataset_name = args_cli.dataset_name

    from output_paths import scene_output_root
    OUTPUT_ROOT = scene_output_root(PROJECT_ROOT, data_source, dataset_name)
    print("OUTPUT_ROOT:", OUTPUT_ROOT)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Build the SAM2 predictor for video (using SAM2.1 hiera large checkpoint and config)
    # sam2_checkpoint = "checkpoints/sam2.1_hiera_large.pt"
    # model_cfg = "configs/sam2.1/sam2.1_hiera_l.yaml"
    # predictor = build_sam2_video_predictor(model_cfg, sam2_checkpoint, device=device)

    # Disable model weight initialization (for faster model loading)
    disable_torch_init()

    # Resolve a Hub model to an exact local snapshot before handing it to DAM.
    # DAM otherwise performs an unpinned repository lookup internally.
    resolved_model_path = args_cli.model_path
    if args_cli.model_revision and not os.path.isdir(resolved_model_path):
        from huggingface_hub import snapshot_download
        resolved_model_path = snapshot_download(
            repo_id=resolved_model_path,
            revision=args_cli.model_revision,
        )
    print("DAM_MODEL_PATH:", resolved_model_path)

    # Initialize the Describe Anything Model (DAM)
    prompt_modes = {"focal_prompt": "full+focal_crop"}
    dam = DescribeAnythingModel(
        model_path=resolved_model_path,
        conv_mode=args_cli.conv_mode,
        prompt_mode=prompt_modes[args_cli.prompt_mode],
    ).to(device)
    dam.eval()
    # import time
    # time_start = time.time()

    with torch.no_grad():
        capt_path = os.path.join(OUTPUT_ROOT, 'all_captions_dam')
        if os.path.exists(capt_path):
            import shutil
            shutil.rmtree(capt_path)

        for object_id in sorted(os.listdir(os.path.join(OUTPUT_ROOT, 'full_videos'))):
            print(object_id)
            if not os.path.isdir(os.path.join(OUTPUT_ROOT, 'full_videos', object_id)):
                continue
            video_path = os.path.join(OUTPUT_ROOT, 'full_videos', object_id, 'topk_image.mp4')
            # cap = cv2.VideoCapture(video_path)
            mask_path = os.path.join(OUTPUT_ROOT, 'full_videos', object_id, 'topk_mask.mp4')
            caption = describe_video(video_path, mask_path)
            print(caption)
            # save individual caption
            capt_file = os.path.join(OUTPUT_ROOT, 'all_captions_dam', object_id+'_caption.txt')
            os.makedirs(os.path.dirname(capt_file), exist_ok=True)
            with open(capt_file, 'w') as f:
                f.write(caption)

            # append to a global file
            all_caps = os.path.join(OUTPUT_ROOT, 'all_captions_dam', 'all_caption_dam.txt')
            with open(all_caps, 'a') as f:
                f.write(f"{object_id}: {caption}\n")
        time_all_end = time.time()
        print(f"Total description time: {time_all_end - time_all_start:.4f} seconds")

    if torch.cuda.is_available():
        peak_mem = torch.cuda.max_memory_allocated() / (1024 ** 2)
        print(f"Peak GPU memory allocated: {peak_mem:.2f} MB")
        # input()
