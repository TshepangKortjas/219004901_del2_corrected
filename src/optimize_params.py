"""Parameter optimisation for Pipeline 1 using manual ground-truth labels."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from config import OPT_LAMBDAS, OPT_MERGE_GAPS, OPT_SIGMAS, OPT_TOP_KS, OUTPUT_OPTIMIZATION
from metrics import evaluate_segments, load_ground_truth
from stage4_score import compute_highlight_scores
from stage5_select import run_selection


def optimise_pipeline1(
    ors_results: list[dict],
    ars_results: list[dict],
    duration: float,
    labels_path: str | Path,
    base_name: str = "experiment",
) -> pd.DataFrame:
    """Grid-search key parameters and rank by F1-score."""
    gt_segments = load_ground_truth(labels_path)
    rows = []

    for lambda_value in OPT_LAMBDAS:
        for top_k in OPT_TOP_KS:
            for sigma in OPT_SIGMAS:
                for merge_gap in OPT_MERGE_GAPS:
                    scores = compute_highlight_scores(
                        ors_results,
                        ars_results,
                        duration,
                        lambda_value=lambda_value,
                        top_k=top_k,
                        sigma=sigma,
                    )
                    selection = run_selection(
                        scores,
                        duration=duration,
                        video_path=None,
                        merge_gap=merge_gap,
                        score_col="hs_smooth",
                    )
                    metrics = evaluate_segments(selection["highlights"], gt_segments, duration)
                    rows.append(
                        {
                            "lambda": lambda_value,
                            "top_k": top_k,
                            "sigma": sigma,
                            "merge_gap": merge_gap,
                            **metrics,
                        }
                    )

    df = pd.DataFrame(rows).sort_values(["f1", "precision", "recall"], ascending=False)
    OUTPUT_OPTIMIZATION.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_OPTIMIZATION / f"{base_name}_parameter_optimization.csv"
    df.to_csv(out_path, index=False)
    print(f"Parameter optimisation saved: {out_path}")
    return df
