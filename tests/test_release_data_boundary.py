# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
RELEASE_PREPARATION_SCRIPTS = (
    ROOT / "scripts" / "gen_sam2_frame_masks.py",
    ROOT / "scripts" / "run_grouping_lift.py",
    ROOT / "scripts" / "run_mask_to_visual_prompt_lift.py",
    ROOT / "scripts" / "run_group_and_caption_to_scene_graph.py",
    ROOT / "scripts" / "visualize_grouping.py",
    ROOT / "scripts" / "demo.py",
)
SCENES = ("figurines", "ramen", "teatime", "waldo_kitchen")
FORBIDDEN_SOURCE_TOKENS = (
    "get_test_cameras(",
    "datasets/ref-lerf",
    "test_json",
    "ground_truth",
    "oracle",
    "evaluate_ref_lerf",
)
FORBIDDEN_CONFIG_KEYS = {
    "frame_names",
    "test_frames",
    "test_views",
    "ground_truth",
    "oracle_ids",
}


def test_release_preparation_does_not_load_benchmark_information():
    for path in RELEASE_PREPARATION_SCRIPTS:
        source = path.read_text().lower()
        for token in FORBIDDEN_SOURCE_TOKENS:
            assert token not in source, f"{path.name} contains forbidden release token: {token}"


def test_oracle_tuning_utility_is_not_in_release_scripts():
    assert not (ROOT / "scripts" / "evaluate_sam2_oracle.py").exists()


def test_benchmark_retrieval_does_not_send_answer_metadata_to_model():
    source = (ROOT / "scripts" / "run_qwenvl_ref_seg.py").read_text().lower()
    for token in ("group_id_overlay", "center_xy", "bbox_xyxy", "ground_truth", "oracle"):
        assert token not in source
    assert '"position": node.get("position")' in source


def test_query_is_canonicalized_from_predicted_scene_map_without_answer_inputs():
    source = (ROOT / "scripts" / "run_qwenvl_ref_seg.py").read_text().lower()
    prompts = (ROOT / "scripts" / "language_prompts.py").read_text().lower()
    start = source.index("def build_rephrase_messages")
    end = source.index("def build_messages", start)
    rephrase_builder = source[start:end]
    assert "raw_query" in rephrase_builder
    assert "scene_map" in rephrase_builder
    assert "if use_query_image" in rephrase_builder
    for token in ("segmentation", "benchmark category", "ground_truth", "oracle"):
        assert token not in rephrase_builder
    assert "canonical = parse_canonical" in source
    assert "use_retrieval_image" in source
    assert "query," in source and "canonical," in source and "view_image," in source
    assert '"--query-image"' in source
    assert '"--no-query-image"' in source
    assert "scene-map-invariant target draft" in prompts
    assert "predicted ids, canonical captions, and 3d positions only" in prompts


def test_release_configs_contain_parameters_only():
    for scene in SCENES:
        for suffix in (".yaml", "_sam2.yaml"):
            path = ROOT / "cfg" / "lerf" / f"{scene}{suffix}"
            values = yaml.safe_load(path.read_text())
            assert isinstance(values, dict) and values
            assert not (FORBIDDEN_CONFIG_KEYS & set(values))


def test_language_stages_share_the_paper_canonical_form():
    prompts = (ROOT / "scripts" / "language_prompts.py").read_text().lower()
    canonical_form = (
        "<category-headed noun phrase>, <appearance details>, "
        "<function/affordance or part-of>, <placement/relation>"
    )
    assert canonical_form in prompts
    assert "preserve every discriminative target constraint stated by" in prompts
    assert "scene-map-invariant target draft" in prompts
    assert "never alternative hypotheses" in prompts


def test_shared_downstream_defaults_are_deterministic_and_scene_agnostic():
    downstream = yaml.safe_load(
        (ROOT / "cfg" / "lerf" / "downstream.yaml").read_text()
    )
    captioning = downstream["captioning"]
    assert captioning["model_path"] == "nvidia/DAM-3B-Video"
    assert len(captioning["model_revision"]) == 40
    assert captioning["prompt_variant"] == "no_icl"
    assert float(captioning["temperature"]) == 0.0
    assert int(captioning["num_beams"]) == 1
    for section in ("reasoning", "query_rephrase", "retrieval"):
        assert len(downstream[section]["model_revision"]) == 40

    retrieval = downstream["retrieval"]
    assert retrieval["use_view_image"] is True
    assert retrieval["adaptive_view_image"] is True
    retrieval_source = (ROOT / "scripts" / "run_qwenvl_ref_seg.py").read_text()
    assert "ADAPTIVE_RETRIEVAL_IMAGE" in retrieval_source

    visual_prompt = downstream["visual_prompt"]
    assert int(visual_prompt["min_visible_frames"]) >= 1
    assert visual_prompt["write_full_streams"] is False
    source = (ROOT / "scripts" / "run_mask_to_visual_prompt_lift.py").read_text()
    assert "min_visible_frames" in source
    for scene in SCENES:
        assert scene not in visual_prompt


def test_scene_map_excludes_captioned_invalid_regions():
    source = (
        ROOT / "scripts" / "run_group_and_caption_to_scene_graph.py"
    ).read_text().lower()
    assert "is_retrievable_caption" in source
    assert "invalid masked region" in source
    assert "masked region is not a valid object" in source


def test_scene_map_build_uses_prediction_assets_only():
    source = (
        ROOT / "scripts" / "run_group_and_caption_to_scene_graph.py"
    ).read_text().lower()
    for token in (
        "test_json",
        "ground_truth",
        "oracle",
        "evaluate_ref_lerf",
    ):
        assert token not in source
