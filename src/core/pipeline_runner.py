"""Coordinator for the two-pipeline HighlightAI experiment."""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import pandas as pd

from config import (
    DATA_LABELS,
    OUTPUT_METRICS,
    OUTPUT_SCORES,
    ensure_directories,
)
from metrics import compare_pipelines, create_label_template
from optimize_params import optimise_pipeline1
from stage1_extract import extract_frames
from stage2_detect import load_yolo, run_detection
from stage3_action import load_action_model, run_action_recognition
from stage4_score import compute_highlight_scores
from stage5_select import run_selection
from stage6_motion_baseline import compute_motion_baseline_scores
from view_scores import save_score_table
from visualise import plot_motion_scores, plot_pipeline_comparison, plot_semantic_scores


def _emit(emit: Callable[[str], None], message: str) -> None:
    if emit:
        emit(message)


def run_full_experiment(
    video_path: str | Path,
    labels_path: str | Path | None = None,
    run_optimization: bool = False,
    emit: Callable[[str], None] = print,
) -> dict:
    """Run Pipeline 1, Pipeline 2, optional metrics, and optional optimisation."""
    ensure_directories()
    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    base = video_path.stem
    _emit(emit, "=== HighlightAI Two-Pipeline Experiment ===")

    # Shared extraction for Pipeline 1
    _emit(emit, "Stage 1: Extracting frames and action clips")
    data = extract_frames(video_path)
    duration = float(data["duration"])

    # Pipeline 1: semantic object + action + scoring
    _emit(emit, "Pipeline 1: Object detection + action relevance + scoring")
    yolo = load_yolo()
    ors_results = run_detection(data["detection_frames"], yolo)
    action_model = load_action_model()
    ars_results = run_action_recognition(data["action_clips"], action_model)
    p1_scores = compute_highlight_scores(ors_results, ars_results, duration)
    p1_csv = OUTPUT_SCORES / f"{base}_pipeline1_semantic_scores.csv"
    p1_scores.to_csv(p1_csv, index=False)
    p1_selection = run_selection(
        p1_scores,
        duration,
        video_path=video_path,
        score_col="hs_smooth",
        suffix="_pipeline1_semantic_highlights",
    )
    p1_plot = plot_semantic_scores(p1_scores, p1_selection["highlights"], base)
    p1_tables = save_score_table(p1_csv)

    # Pipeline 2: baseline motion energy
    _emit(emit, "Pipeline 2: Motion-energy baseline")
    p2_scores, p2_duration = compute_motion_baseline_scores(video_path)
    p2_csv = OUTPUT_SCORES / f"{base}_pipeline2_motion_scores.csv"
    p2_scores.to_csv(p2_csv, index=False)
    p2_selection = run_selection(
        p2_scores,
        p2_duration,
        video_path=video_path,
        score_col="motion_smooth",
        suffix="_pipeline2_motion_highlights",
    )
    p2_plot = plot_motion_scores(p2_scores, p2_selection["highlights"], base)
    p2_tables = save_score_table(p2_csv)

    comparison_plot = plot_pipeline_comparison(p1_scores, p2_scores, base)

    metrics_df = None
    optimisation_df = None
    label_template = None

    if labels_path and Path(labels_path).exists():
        _emit(emit, "Evaluating both pipelines against manual labels")
        metrics_df = compare_pipelines(
            p1_selection["highlights"],
            p2_selection["highlights"],
            labels_path,
            duration,
        )
        metrics_path = OUTPUT_METRICS / f"{base}_pipeline_metrics.csv"
        metrics_df.to_csv(metrics_path, index=False)

        if run_optimization:
            _emit(emit, "Running parameter optimisation for Pipeline 1")
            optimisation_df = optimise_pipeline1(
                ors_results,
                ars_results,
                duration,
                labels_path,
                base_name=base,
            )
    else:
        label_template = create_label_template(DATA_LABELS / "manual_labels_template.csv")
        _emit(emit, f"No manual labels supplied. Template available at: {label_template}")

    return {
        "base": base,
        "duration": duration,
        "pipeline1": {
            "scores": p1_scores,
            "csv": str(p1_csv),
            "selection": p1_selection,
            "plot": p1_plot,
            "tables": p1_tables,
        },
        "pipeline2": {
            "scores": p2_scores,
            "csv": str(p2_csv),
            "selection": p2_selection,
            "plot": p2_plot,
            "tables": p2_tables,
        },
        "comparison_plot": comparison_plot,
        "metrics": metrics_df,
        "optimization": optimisation_df,
        "label_template": label_template,
    }
