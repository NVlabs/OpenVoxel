#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

"""Interactive free-form OpenVoxel query demo.

The demo retrieves only from predicted scene-map captions and displays the
predicted per-group videos produced by the standard OpenVoxel pipeline. It does
not read benchmark queries, test images, or ground-truth masks.
"""

from __future__ import annotations

import argparse
from functools import partial
import json
from pathlib import Path
import re
import sys
from typing import Any

import gradio as gr
import torch
import yaml
from transformers import AutoProcessor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from language_prompts import (  # noqa: E402
    QUERY_REPHRASE_SYSTEM_PROMPT,
    RETRIEVAL_SYSTEM_PROMPT,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Launch the OpenVoxel free-form 3D group query demo.")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "lerf",
        help="Directory containing one completed OpenVoxel output per scene.",
    )
    parser.add_argument(
        "--model",
        default="Qwen/Qwen3-VL-8B-Instruct",
        help="Shared query canonicalization and retrieval model.",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    return parser.parse_args()


def load_qwen(model_name: str):
    try:
        from transformers import AutoModelForImageTextToText

        model = AutoModelForImageTextToText.from_pretrained(
            model_name,
            device_map="auto",
            dtype="auto",
        )
    except Exception:
        from transformers import Qwen2_5_VLForConditionalGeneration

        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_name,
            device_map="auto",
            dtype="auto",
        )
    processor = AutoProcessor.from_pretrained(model_name)
    model.eval()
    return model, processor


def extract_json(text: str) -> dict[str, Any]:
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if match is None:
        raise ValueError(f"Model did not return JSON: {text}")
    value = json.loads(match.group(0))
    if not isinstance(value, dict):
        raise ValueError(f"Expected one JSON object, received: {value!r}")
    return value


class OpenVoxelDemo:
    def __init__(self, output_root: Path, model_name: str):
        self.output_root = output_root.resolve()
        self.scenes = self._discover_scenes()
        if not self.scenes:
            raise FileNotFoundError(
                f"No completed scene_map.json files found below "
                f"{self.output_root}")
        downstream_path = PROJECT_ROOT / "cfg" / "lerf" / "downstream.yaml"
        downstream = yaml.safe_load(downstream_path.read_text()) or {}
        self.rephrase_config = downstream.get("query_rephrase", {})
        self.retrieval_config = downstream.get("retrieval", {})
        if model_name in {
            "Qwen/Qwen3-VL-8B-Instruct", "Qwen/Qwen3.5-9B",
            "Qwen/Qwen3.5-27B", "Qwen/Qwen3.5-35B-A3B",
        }:
            from qwen_models import format_qwen_messages, load_qwen_pinned, resolve_qwen_revision

            revision = resolve_qwen_revision(model_name, None, downstream["reasoning"])
            self.model, self.processor = load_qwen_pinned(model_name, revision=revision)
            self.model.eval()
            self.format_messages = partial(format_qwen_messages, self.processor, model_name)
        else:
            self.model, self.processor = load_qwen(model_name)
            self.format_messages = partial(
                self.processor.apply_chat_template, tokenize=False, add_generation_prompt=True
            )

    def _discover_scenes(self) -> list[str]:
        if not self.output_root.is_dir():
            return []
        return sorted(
            path.parent.name
            for path in self.output_root.glob("*/scene_map.json")
            if path.is_file()
        )

    def _generate(self, messages: list[dict], config: dict) -> str:
        prompt = self.format_messages(messages)
        inputs = self.processor(
            text=[prompt],
            padding=True,
            return_tensors="pt",
        ).to(self.model.device)
        with torch.inference_mode():
            generated = self.model.generate(
                **inputs,
                max_new_tokens=int(config.get("max_new_tokens", 96)),
                do_sample=False,
                num_beams=int(config.get("num_beams", 1)),
            )
        trimmed = [
            output[len(source):]
            for source, output in zip(inputs.input_ids, generated)
        ]
        return self.processor.batch_decode(
            trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0].strip()

    def _canonicalize(self, query: str) -> tuple[str, str]:
        messages = [
            {"role": "system", "content": QUERY_REPHRASE_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f'raw query: "{query}"\n\n'
                    "Return the canonical JSON now using the ordered paper "
                    "template: category noun, appearance, optional "
                    "function/part-of, optional relation."
                ),
            },
        ]
        response = self._generate(messages, self.rephrase_config)
        payload = extract_json(response)
        canonical = payload.get("canonical")
        if not isinstance(canonical, str) or not canonical.strip():
            raise ValueError(
                f"Canonicalization returned no usable caption: {response}")
        return canonical.strip(), response

    def _retrieve(
        self,
        scene_map: dict,
        query: str,
        canonical: str,
    ) -> tuple[list[int], str]:
        public_map = {
            "nodes": [
                {
                    "id": node["id"],
                    "caption": node.get("caption", ""),
                    "position": node.get("position"),
                }
                for node in scene_map.get("nodes", [])
            ]
        }
        messages = [
            {"role": "system", "content": RETRIEVAL_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"scene_map:\n{json.dumps(public_map)}\n\n"
                    f'raw_query: "{query}"\n\n'
                    f'canonical: "{canonical}"\n\n'
                    "Return the matching ID JSON now. Choose one best target. "
                    "Use at most two IDs only for adjacent predicted fragments "
                    "of the same physical target."
                ),
            },
        ]
        response = self._generate(messages, self.retrieval_config)
        payload = extract_json(response)
        selected = payload.get("id")
        if isinstance(selected, int):
            ids = [selected]
        elif (
            isinstance(selected, list)
            and 1 <= len(selected) <= 2
            and all(isinstance(value, int) for value in selected)
        ):
            ids = selected
        else:
            raise ValueError(f"Retrieval returned an invalid ID: {response}")

        valid_ids = {int(node["id"]) for node in public_map["nodes"]}
        if any(group_id not in valid_ids for group_id in ids):
            raise ValueError(
                f"Retrieval returned an ID absent from the scene map: {ids}")
        return ids, response

    def _video_path(
        self,
        scene: str,
        group_id: int,
        masked: bool,
    ) -> str | None:
        group_root = (
            self.output_root / scene / "full_videos" / f"object_{group_id}")
        candidates = (
            ("topk_masked_video.mp4", "mask.mp4")
            if masked
            else ("topk_image.mp4", "image.mp4")
        )
        for name in candidates:
            path = group_root / name
            if path.is_file():
                return str(path)
        return None

    def query(self, scene: str, query: str):
        query = (query or "").strip()
        if scene not in self.scenes:
            raise gr.Error(f"Unknown or incomplete scene: {scene}")
        if not query:
            raise gr.Error("Enter a referring expression.")
        if len(query) > 1000:
            raise gr.Error("Keep the query below 1000 characters.")

        try:
            scene_map_path = self.output_root / scene / "scene_map.json"
            scene_map = json.loads(scene_map_path.read_text())
            nodes = {
                int(node["id"]): node
                for node in scene_map.get("nodes", [])
            }
            canonical, canonical_response = self._canonicalize(query)
            ids, retrieval_response = self._retrieve(
                scene_map, query, canonical)
        except Exception as error:
            raise gr.Error(str(error)) from error

        selected = [
            {
                "id": group_id,
                "caption": nodes[group_id].get("caption", ""),
                "position": nodes[group_id].get("position"),
            }
            for group_id in ids
        ]
        details = {
            "query": query,
            "canonical": canonical,
            "selected_groups": selected,
            "canonicalization_response": canonical_response,
            "retrieval_response": retrieval_response,
        }
        first = ids[0]
        second = ids[1] if len(ids) == 2 else None
        return (
            canonical,
            details,
            self._video_path(scene, first, masked=True),
            self._video_path(scene, first, masked=False),
            (
                self._video_path(scene, second, masked=True)
                if second is not None else None
            ),
            (
                self._video_path(scene, second, masked=False)
                if second is not None else None
            ),
        )


def build_app(demo: OpenVoxelDemo) -> gr.Blocks:
    with gr.Blocks(title="OpenVoxel free-form query demo") as app:
        gr.Markdown(
            "# OpenVoxel free-form query demo\n"
            "Enter any referring expression. OpenVoxel retrieves from the "
            "predicted 3D scene map and shows the selected voxel group. No "
            "benchmark annotations or test queries are used."
        )
        with gr.Row():
            scene = gr.Dropdown(
                choices=demo.scenes,
                value=demo.scenes[0],
                label="Scene",
            )
            query = gr.Textbox(
                label="Query",
                placeholder=(
                    "Example form: the red container beside the cup"),
                scale=3,
            )
        submit = gr.Button("Find group", variant="primary")
        canonical = gr.Textbox(label="Canonical query", interactive=False)
        details = gr.JSON(label="Selection details")
        with gr.Row():
            primary_masked = gr.Video(label="Selected group")
            primary_context = gr.Video(label="Selected group RGB views")
        with gr.Row():
            secondary_masked = gr.Video(
                label="Second fragment (only for split objects)")
            secondary_context = gr.Video(
                label="Second fragment RGB views")

        outputs = [
            canonical,
            details,
            primary_masked,
            primary_context,
            secondary_masked,
            secondary_context,
        ]
        submit.click(demo.query, inputs=[scene, query], outputs=outputs)
        query.submit(demo.query, inputs=[scene, query], outputs=outputs)
    return app


def main() -> None:
    args = parse_args()
    demo = OpenVoxelDemo(args.output_root, args.model)
    app = build_app(demo)
    app.queue(default_concurrency_limit=1).launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
    )


if __name__ == "__main__":
    main()
