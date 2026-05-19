"""Stage 4: combine ORS and ARS into the final Highlight Score."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from config import DETECTION_FPS, GAUSSIAN_SIGMA, HIGHLIGHT_TOP_K, LAMBDA


def compute_highlight_scores(
    ors_results: list[dict],
    ars_results: list[dict],
    duration: float,
    lambda_value: float = LAMBDA,
    sigma: float = GAUSSIAN_SIGMA,
    top_k: float = HIGHLIGHT_TOP_K,
    detection_fps: int = DETECTION_FPS,
) -> pd.DataFrame:
    """Compute timestamped Highlight Scores for Pipeline 1.

    Pipeline 1 combines semantic object evidence (ORS) and temporal action
    evidence (ARS), then smooths the score and marks the top-k moments.
    """
    if not ors_results:
        raise ValueError("ORS results are empty. Stage 2 must run before Stage 4.")

    timestamps = np.array([float(r["timestamp"]) for r in ors_results], dtype=float)
    ors_values = np.array([float(r["ors"]) for r in ors_results], dtype=float)

    if ars_results:
        ars_times = np.array([float(r["start_sec"]) for r in ars_results], dtype=float)
        ars_values = np.array([float(r["ars"]) for r in ars_results], dtype=float)
        # np.interp requires increasing times. Defensive sorting keeps it stable.
        order = np.argsort(ars_times)
        ars_times = ars_times[order]
        ars_values = ars_values[order]
        ars_interp = np.interp(timestamps, ars_times, ars_values)
    else:
        ars_interp = np.zeros_like(ors_values)

    hs_raw = lambda_value * ors_values + (1.0 - lambda_value) * ars_interp
    smooth_sigma = max(0.01, sigma * max(detection_fps, 1))
    hs_smooth = gaussian_filter1d(hs_raw, sigma=smooth_sigma)

    percentile = (1.0 - top_k) * 100.0
    cutoff = float(np.percentile(hs_smooth, percentile))
    is_highlight = hs_smooth >= cutoff

    print(
        f"Semantic threshold={cutoff:.3f} | selected={int(is_highlight.sum())}/{len(is_highlight)} samples"
    )

    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "ors": ors_values,
            "ars": ars_interp,
            "hs_raw": hs_raw,
            "hs_smooth": hs_smooth,
            "is_highlight": is_highlight,
            "pipeline": "pipeline_1_semantic",
        }
    )
