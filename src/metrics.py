"""Evaluation utilities for comparing Pipeline 1 and Pipeline 2."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from config import METRIC_FPS


def load_ground_truth(labels_path: str | Path) -> list[tuple[float, float]]:
    """Load manual highlight intervals from a CSV file with start,end columns."""
    path = Path(labels_path)
    if not path.exists():
        raise FileNotFoundError(f"Ground-truth label file not found: {path}")

    df = pd.read_csv(path)
    required = {"start", "end"}
    if not required.issubset(df.columns):
        raise ValueError("Label CSV must contain start and end columns.")

    segments = []
    for _, row in df.iterrows():
        start = float(row["start"])
        end = float(row["end"])
        if end > start:
            segments.append((start, end))
    return segments


def create_label_template(path: str | Path) -> str:
    """Create a manual label template if one does not already exist."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        pd.DataFrame(
            [
                {"start": 10, "end": 15, "label": "highlight"},
                {"start": 35, "end": 42, "label": "highlight"},
                {"start": 70, "end": 78, "label": "highlight"},
            ]
        ).to_csv(path, index=False)
    return str(path)


def segments_to_mask(segments: list[tuple[float, float]], duration: float, fps: int = METRIC_FPS) -> np.ndarray:
    length = max(1, int(np.ceil(duration * fps)))
    mask = np.zeros(length, dtype=bool)
    for start, end in segments:
        a = max(0, int(np.floor(start * fps)))
        b = min(length, int(np.ceil(end * fps)))
        if b > a:
            mask[a:b] = True
    return mask


def evaluate_segments(
    predicted_segments: list[tuple[float, float, float]] | list[tuple[float, float]],
    ground_truth_segments: list[tuple[float, float]],
    duration: float,
    fps: int = METRIC_FPS,
) -> dict:
    """Compute precision, recall, F1, summary ratio, and segment count."""
    pred_simple = [(float(s[0]), float(s[1])) for s in predicted_segments]
    gt_simple = [(float(s), float(e)) for s, e in ground_truth_segments]

    pred_mask = segments_to_mask(pred_simple, duration, fps=fps)
    gt_mask = segments_to_mask(gt_simple, duration, fps=fps)

    tp = int(np.logical_and(pred_mask, gt_mask).sum())
    fp = int(np.logical_and(pred_mask, ~gt_mask).sum())
    fn = int(np.logical_and(~pred_mask, gt_mask).sum())

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    selected_seconds = float(pred_mask.sum() / fps)
    gt_seconds = float(gt_mask.sum() / fps)

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "selected_seconds": selected_seconds,
        "ground_truth_seconds": gt_seconds,
        "summary_ratio": selected_seconds / duration if duration else 0.0,
        "num_segments": len(pred_simple),
        "tp_seconds": tp / fps,
        "fp_seconds": fp / fps,
        "fn_seconds": fn / fps,
    }


def compare_pipelines(
    p1_segments: list[tuple[float, float, float]],
    p2_segments: list[tuple[float, float, float]],
    labels_path: str | Path,
    duration: float,
) -> pd.DataFrame:
    gt = load_ground_truth(labels_path)
    rows = []
    for method, segments in [
        ("Pipeline 1: Object + Action + Highlight Score", p1_segments),
        ("Pipeline 2: Motion-Energy Baseline", p2_segments),
    ]:
        metrics = evaluate_segments(segments, gt, duration)
        metrics["method"] = method
        rows.append(metrics)
    return pd.DataFrame(rows)[
        [
            "method",
            "precision",
            "recall",
            "f1",
            "summary_ratio",
            "selected_seconds",
            "num_segments",
            "tp_seconds",
            "fp_seconds",
            "fn_seconds",
        ]
    ]
