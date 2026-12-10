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

"""Evaluate OpenVoxel masks on the Ref-LERF benchmark.

The official Ref-LERF score is the mean of the binary mask IoUs over all
non-empty ground-truth instances.  This evaluator follows that convention and
also reports useful completeness and per-frame/per-category diagnostics.

OpenVoxel currently writes flat prediction names such as
``00083green apple.png`` while Ref-LERF stores the corresponding annotation as
``frame_00083/green apple.png``.  Both that flat layout and a directory layout
matching the ground truth are accepted.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class RefLerfInstance:
    frame: str
    category: str
    sentence: str
    gt_relative_path: Path
    prediction_name: str


@dataclass
class InstanceResult:
    frame: str
    category: str
    sentence: str
    gt_path: str
    prediction_path: str
    gt_pixels: int
    prediction_pixels: int
    intersection: int
    union: int
    iou: float
    dice: float
    precision: float
    recall: float
    pixel_accuracy: float
    missing_prediction: bool


def _first_sentence(value: Any) -> str:
    if isinstance(value, list):
        return str(value[0]) if value else ""
    return str(value or "")


def _prediction_name(segmentation: str) -> str:
    """Convert frame_00083/object.png to OpenVoxel's flat output name."""
    relative = Path(segmentation)
    frame_digits = "".join(character for character in relative.parent.name if character.isdigit())
    if not frame_digits:
        raise ValueError(f"Cannot extract a frame number from segmentation path: {segmentation}")
    # run_qwenvl_ref_seg.py removes slashes from the query-derived output name.
    safe_name = relative.name.replace("/", "")
    return f"{frame_digits}{safe_name}"


def load_instances(json_dir: Path) -> list[RefLerfInstance]:
    json_paths = sorted(json_dir.glob("*.json"))
    if not json_paths:
        raise FileNotFoundError(f"No Ref-LERF annotation JSON files found in {json_dir}")

    instances: list[RefLerfInstance] = []
    seen_keys: set[tuple[str, str]] = set()
    for json_path in json_paths:
        with json_path.open("r", encoding="utf-8") as handle:
            annotation = json.load(handle)

        if not isinstance(annotation, dict) or "info" not in annotation or "object" not in annotation:
            raise ValueError(f"Unexpected Ref-LERF JSON schema in {json_path}")

        image_name = str(annotation["info"].get("name", json_path.stem))
        frame = Path(image_name).stem
        objects = annotation["object"]
        if not isinstance(objects, list):
            raise ValueError(f"Expected 'object' to be a list in {json_path}")

        for object_annotation in objects:
            category = str(object_annotation["category"])
            segmentation = str(object_annotation["segmentation"])
            gt_relative_path = Path(segmentation)
            key = (frame, category)
            if key in seen_keys:
                raise ValueError(f"Duplicate Ref-LERF instance {key} in {json_path}")
            seen_keys.add(key)
            instances.append(
                RefLerfInstance(
                    frame=frame,
                    category=category,
                    sentence=_first_sentence(object_annotation.get("sentence", "")),
                    gt_relative_path=gt_relative_path,
                    prediction_name=_prediction_name(segmentation),
                )
            )

    return instances


def load_binary_mask(path: Path, threshold: int) -> np.ndarray:
    with Image.open(path) as image:
        array = np.asarray(image)
    if array.ndim == 3:
        array = np.any(array > threshold, axis=-1)
    else:
        array = array > threshold
    if array.ndim != 2:
        raise ValueError(f"Expected a 2D mask at {path}, got shape {array.shape}")
    return np.asarray(array, dtype=bool)


def resolve_prediction_path(prediction_dir: Path, instance: RefLerfInstance) -> Path:
    candidates = (
        prediction_dir / instance.prediction_name,
        prediction_dir / instance.gt_relative_path,
        prediction_dir / instance.frame / instance.gt_relative_path.name,
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[0]


def safe_divide(numerator: int, denominator: int, *, empty_value: float = 0.0) -> float:
    return float(numerator / denominator) if denominator else empty_value


def evaluate_instance(
    instance: RefLerfInstance,
    ground_truth_dir: Path,
    prediction_dir: Path,
    threshold: int,
) -> InstanceResult | None:
    ground_truth_path = ground_truth_dir / instance.gt_relative_path
    if not ground_truth_path.is_file():
        raise FileNotFoundError(
            f"Missing ground-truth mask for {instance.frame}/{instance.category}: "
            f"{ground_truth_path}"
        )

    ground_truth = load_binary_mask(ground_truth_path, threshold)
    gt_pixels = int(ground_truth.sum())
    # Match the official evaluator: empty ground-truth masks are not scored.
    if gt_pixels == 0:
        return None

    prediction_path = resolve_prediction_path(prediction_dir, instance)
    missing_prediction = not prediction_path.is_file()
    if missing_prediction:
        prediction = np.zeros_like(ground_truth)
    else:
        prediction = load_binary_mask(prediction_path, threshold)
        if prediction.shape != ground_truth.shape:
            raise ValueError(
                f"Mask shape mismatch for {instance.frame}/{instance.category}: "
                f"prediction {prediction.shape} versus ground truth {ground_truth.shape}. "
                "Ref-LERF evaluation does not resize masks."
            )

    prediction_pixels = int(prediction.sum())
    intersection = int(np.logical_and(prediction, ground_truth).sum())
    union = int(np.logical_or(prediction, ground_truth).sum())
    true_negative = int(np.logical_and(~prediction, ~ground_truth).sum())

    iou = safe_divide(intersection, union, empty_value=1.0)
    dice = safe_divide(2 * intersection, prediction_pixels + gt_pixels, empty_value=1.0)
    precision = safe_divide(intersection, prediction_pixels)
    recall = safe_divide(intersection, gt_pixels)
    pixel_accuracy = safe_divide(intersection + true_negative, ground_truth.size)

    return InstanceResult(
        frame=instance.frame,
        category=instance.category,
        sentence=instance.sentence,
        gt_path=str(ground_truth_path),
        prediction_path=str(prediction_path),
        gt_pixels=gt_pixels,
        prediction_pixels=prediction_pixels,
        intersection=intersection,
        union=union,
        iou=iou,
        dice=dice,
        precision=precision,
        recall=recall,
        pixel_accuracy=pixel_accuracy,
        missing_prediction=missing_prediction,
    )


def mean(values: Iterable[float]) -> float:
    values = list(values)
    return float(np.mean(values)) if values else math.nan


def aggregate_grouped(
    results: list[InstanceResult], attribute: str
) -> dict[str, dict[str, float | int]]:
    grouped: dict[str, list[InstanceResult]] = defaultdict(list)
    for result in results:
        grouped[str(getattr(result, attribute))].append(result)
    return {
        key: {
            "count": len(group),
            "miou": mean(item.iou for item in group),
            "mean_dice": mean(item.dice for item in group),
        }
        for key, group in sorted(grouped.items())
    }


def build_report(
    scene: str,
    seed: int,
    json_dir: Path,
    ground_truth_dir: Path,
    prediction_dir: Path,
    instances: list[RefLerfInstance],
    results: list[InstanceResult],
    skipped_empty_gt: int,
    extra_predictions: list[str],
    split_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    missing = [result for result in results if result.missing_prediction]
    report = {
        "benchmark": "Ref-LERF",
        "primary_metric": "instance-wise mean IoU over non-empty GT masks",
        "scene": scene,
        "seed": seed,
        "paths": {
            "annotations": str(json_dir),
            "ground_truth": str(ground_truth_dir),
            "predictions": str(prediction_dir),
        },
        "counts": {
            "annotated_instances": len(instances),
            "scored_instances": len(results),
            "skipped_empty_ground_truth": skipped_empty_gt,
            "missing_predictions": len(missing),
            "extra_predictions": len(extra_predictions),
        },
        "metrics": {
            "miou": mean(result.iou for result in results),
            "mean_dice": mean(result.dice for result in results),
            "mean_precision": mean(result.precision for result in results),
            "mean_recall": mean(result.recall for result in results),
            "mean_pixel_accuracy": mean(result.pixel_accuracy for result in results),
        },
        "per_frame": aggregate_grouped(results, "frame"),
        "per_category": aggregate_grouped(results, "category"),
        "missing_predictions": [result.prediction_path for result in missing],
        "extra_predictions": extra_predictions,
        "instances": [asdict(result) for result in results],
    }
    if split_metadata is not None:
        report["evaluation_split"] = split_metadata
    return report


def select_manifest_split(
    instances: list[RefLerfInstance],
    manifest_path: Path,
    scene: str,
    split_name: str,
) -> tuple[list[RefLerfInstance], dict[str, Any]]:
    with manifest_path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    scenes = manifest.get("scenes", {})
    if scene not in scenes:
        raise ValueError(f"Split manifest has no scene named {scene!r}")
    split_key = f"{split_name}_cases"
    scene_split = scenes[scene]
    if split_key not in scene_split:
        raise ValueError(f"Split manifest has no {split_key!r} entry for {scene!r}")

    selected_cases = [str(value) for value in scene_split[split_key]]
    selected_set = set(selected_cases)
    if len(selected_set) != len(selected_cases):
        raise ValueError(f"Split manifest contains duplicate {split_name} cases for {scene}")
    validation_set = set(map(str, scene_split.get("validation_cases", [])))
    locked_set = set(map(str, scene_split.get("locked_test_cases", [])))
    overlap = validation_set & locked_set
    if overlap:
        raise ValueError(f"Validation/locked-test case overlap for {scene}: {sorted(overlap)}")

    available_cases = {instance.category for instance in instances}
    declared_cases = validation_set | locked_set
    if declared_cases != available_cases:
        missing = sorted(available_cases - declared_cases)
        unknown = sorted(declared_cases - available_cases)
        raise ValueError(
            f"Split manifest coverage mismatch for {scene}; missing={missing}, unknown={unknown}"
        )
    selected = [instance for instance in instances if instance.category in selected_set]
    if not selected:
        raise ValueError(f"Split {split_name!r} selected no instances for {scene}")
    return selected, {
        "name": split_name,
        "manifest": str(manifest_path),
        "protocol": manifest.get("protocol", "unspecified"),
        "version": manifest.get("version", 1),
        "case_key": manifest.get("case_key", "category"),
        "cases": selected_cases,
        "case_count": len(selected_cases),
    }


def find_ground_truth_dir(scene_root: Path, explicit_path: Path | None) -> Path:
    if explicit_path is not None:
        path = explicit_path.resolve()
        if not path.is_dir():
            raise FileNotFoundError(f"Ground-truth directory does not exist: {path}")
        return path

    # Ref-LERF's mask/ contains the manually annotated test masks.  gt_mask/
    # covers all frames and is accepted as a fallback by the official loader.
    for directory_name in ("mask", "gt_mask"):
        candidate = scene_root / directory_name
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError(
        f"No Ref-LERF ground-truth directory found under {scene_root}. "
        "Expected mask/ (preferred) or gt_mask/. Pass --gt-dir explicitly if "
        "the masks live elsewhere."
    )


def print_summary(report: dict[str, Any]) -> None:
    counts = report["counts"]
    metrics = report["metrics"]
    print(f"Ref-LERF evaluation: {report['scene']} (seed {report['seed']})")
    if "evaluation_split" in report:
        split = report["evaluation_split"]
        print(f"Split: {split['name']} ({split['case_count']} disjoint category cases)")
    print(
        "Instances: "
        f"{counts['scored_instances']} scored / {counts['annotated_instances']} annotated; "
        f"{counts['missing_predictions']} missing predictions; "
        f"{counts['skipped_empty_ground_truth']} empty GT skipped"
    )
    print(f"mIoU:          {metrics['miou'] * 100:.2f}%")
    print(f"Mean Dice:     {metrics['mean_dice'] * 100:.2f}%")
    print(f"Mean Precision:{metrics['mean_precision'] * 100:8.2f}%")
    print(f"Mean Recall:   {metrics['mean_recall'] * 100:8.2f}%")
    print("Per-frame mIoU:")
    for frame, values in report["per_frame"].items():
        print(f"  {frame}: {values['miou'] * 100:6.2f}% ({values['count']} instances)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate OpenVoxel binary masks on Ref-LERF using instance-wise mIoU."
    )
    parser.add_argument("scene", help="Ref-LERF scene name, for example 'figurines'.")
    parser.add_argument("--seed", type=int, default=2026, help="Prediction seed (default: 2026).")
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=PROJECT_ROOT / "datasets" / "Ref-lerf",
        help="Directory containing Ref-LERF scene directories.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "lerf",
        help="Directory containing OpenVoxel scene outputs.",
    )
    parser.add_argument("--json-dir", type=Path, help="Override test_json annotation directory.")
    parser.add_argument("--gt-dir", type=Path, help="Override mask/ ground-truth directory.")
    parser.add_argument("--pred-dir", type=Path, help="Override prediction directory.")
    parser.add_argument(
        "--threshold",
        type=int,
        default=0,
        help="A mask pixel is foreground when its value is greater than this (default: 0).",
    )
    parser.add_argument(
        "--allow-missing",
        action="store_true",
        help="Score missing predictions as empty masks instead of failing completeness validation.",
    )
    parser.add_argument(
        "--report",
        type=Path,
        help="JSON report path (default: <scene output>/ref_lerf_eval_<seed>.json).",
    )
    parser.add_argument(
        "--split-manifest",
        type=Path,
        help="JSON manifest defining disjoint validation_cases and locked_test_cases.",
    )
    parser.add_argument(
        "--split",
        choices=("validation", "locked_test"),
        help="Evaluate only this manifest split; requires --split-manifest.",
    )
    parser.add_argument(
        "--unlock-locked-test",
        action="store_true",
        help="Required acknowledgment before evaluating the locked_test split.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not 0 <= args.threshold <= 255:
        raise ValueError("--threshold must be between 0 and 255")

    scene_root = args.dataset_root.resolve() / args.scene
    json_dir = (args.json_dir or scene_root / "json" / "test_json").resolve()
    ground_truth_dir = find_ground_truth_dir(scene_root, args.gt_dir)
    scene_output_dir = args.output_root.resolve() / args.scene
    prediction_dir = (
        args.pred_dir or scene_output_dir / f"ref_lerf_ours_masks_{args.seed}"
    ).resolve()
    if not prediction_dir.is_dir():
        raise FileNotFoundError(f"Prediction directory does not exist: {prediction_dir}")

    all_instances = load_instances(json_dir)
    if (args.split_manifest is None) != (args.split is None):
        raise ValueError("--split-manifest and --split must be provided together")
    if args.split == "locked_test" and not args.unlock_locked_test:
        raise ValueError(
            "The locked_test split is sealed during prompt development. "
            "Pass --unlock-locked-test only for the final frozen-prompt evaluation."
        )
    split_metadata = None
    instances = all_instances
    if args.split_manifest is not None and args.split is not None:
        instances, split_metadata = select_manifest_split(
            all_instances,
            args.split_manifest.resolve(),
            args.scene,
            args.split,
        )
    results: list[InstanceResult] = []
    skipped_empty_gt = 0
    for instance in instances:
        result = evaluate_instance(
            instance,
            ground_truth_dir=ground_truth_dir,
            prediction_dir=prediction_dir,
            threshold=args.threshold,
        )
        if result is None:
            skipped_empty_gt += 1
        else:
            results.append(result)

    expected_prediction_names = {instance.prediction_name for instance in all_instances}
    actual_prediction_names = {
        path.name for path in prediction_dir.iterdir() if path.is_file() and path.suffix.lower() == ".png"
    }
    extra_predictions = sorted(actual_prediction_names - expected_prediction_names)
    missing_predictions = [result for result in results if result.missing_prediction]
    if missing_predictions and not args.allow_missing:
        preview = "\n  ".join(result.prediction_path for result in missing_predictions[:10])
        raise FileNotFoundError(
            f"Missing {len(missing_predictions)} of {len(results)} scored predictions. "
            f"First missing paths:\n  {preview}\n"
            "Pass --allow-missing to score them as empty masks (IoU 0)."
        )
    if not results:
        raise RuntimeError("No non-empty Ref-LERF instances were available to score")

    report = build_report(
        scene=args.scene,
        seed=args.seed,
        json_dir=json_dir,
        ground_truth_dir=ground_truth_dir,
        prediction_dir=prediction_dir,
        instances=instances,
        results=results,
        skipped_empty_gt=skipped_empty_gt,
        extra_predictions=extra_predictions,
        split_metadata=split_metadata,
    )
    print_summary(report)

    default_report_name = f"ref_lerf_eval_{args.seed}"
    if args.split is not None:
        default_report_name += f"_{args.split}"
    report_path = (args.report or scene_output_dir / f"{default_report_name}.json").resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    print(f"Report: {report_path}")
    if extra_predictions:
        print(
            f"Warning: ignored {len(extra_predictions)} extra PNG prediction(s) not present "
            "in the test annotations.",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, ValueError, RuntimeError) as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(2)
