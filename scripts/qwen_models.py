# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

"""Pinned vision-language models used in the Ref-LERF comparison."""

from transformers import AutoModelForImageTextToText, AutoProcessor


QWEN35_REVISIONS = {
    "Qwen/Qwen3.5-9B": "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
    "Qwen/Qwen3.5-27B": "fc05daec18b0a78c049392ed2e771dde82bdf654",
    "Qwen/Qwen3.5-35B-A3B": "59d61f3ce65a6d9863b86d2e96597125219dc754",
}


def resolve_qwen_revision(model_name, requested_revision, config):
    if requested_revision is not None:
        return requested_revision
    if model_name == config.get("model"):
        return config.get("model_revision")
    return QWEN35_REVISIONS.get(model_name)


def load_qwen_pinned(model_name: str, device_map="auto", revision=None):
    if model_name != "Qwen/Qwen3-VL-8B-Instruct" and model_name not in QWEN35_REVISIONS:
        raise RuntimeError(f"unexpected VLM: {model_name}")
    if not revision:
        raise RuntimeError("Qwen model revision must be pinned")

    model = AutoModelForImageTextToText.from_pretrained(
        model_name, revision=revision, device_map=device_map, dtype="auto"
    )
    processor = AutoProcessor.from_pretrained(model_name, revision=revision)
    if "Qwen3" not in type(model).__name__:
        raise RuntimeError(f"unexpected loaded model class: {type(model).__name__}")
    print("VLM_CLASS:", type(model).__name__)
    return model, processor


def format_qwen_messages(processor, model_name: str, messages):
    # Qwen3.5 defaults to thinking. Use its direct-answer template for the
    # bounded caption / JSON outputs and preserve the original 8B template.
    kwargs = {"enable_thinking": False} if model_name in QWEN35_REVISIONS else {}
    return processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, **kwargs
    )
