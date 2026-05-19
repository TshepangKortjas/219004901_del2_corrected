"""Stage 3: action relevance estimation from short clips.

This module does not use YOLO. YOLO is only used for object detection in
Stage 2. Here, action relevance is estimated from temporal change inside
short clips using optical-flow motion magnitude.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from tqdm import tqdm


@dataclass
class OpticalFlowActionEstimator:
    """Lightweight action relevance estimator for 2-second clips."""

    resize_to: tuple[int, int] = (224, 224)

    def score_clip(self, clip_frames: list[Any]) -> tuple[float, str]:
        if len(clip_frames) < 2:
            return 0.0, "insufficient_frames"

        gray_frames = []
        for frame in clip_frames:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray = cv2.resize(gray, self.resize_to)
            gray_frames.append(gray)

        magnitudes = []
        for prev, curr in zip(gray_frames[:-1], gray_frames[1:]):
            flow = cv2.calcOpticalFlowFarneback(
                prev,
                curr,
                None,
                pyr_scale=0.5,
                levels=2,
                winsize=15,
                iterations=2,
                poly_n=5,
                poly_sigma=1.2,
                flags=0,
            )
            mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
            magnitudes.append(float(np.mean(mag)))

        mean_motion = float(np.mean(magnitudes)) if magnitudes else 0.0
        # Convert raw optical-flow magnitude into a bounded score.
        ars = float(np.clip(1.0 - np.exp(-0.35 * mean_motion), 0.0, 1.0))

        if ars >= 0.65:
            label = "high_action"
        elif ars >= 0.35:
            label = "moderate_action"
        else:
            label = "low_action"
        return ars, label


def load_action_model() -> OpticalFlowActionEstimator:
    """Return the action relevance estimator.

    The name is kept for compatibility with the original project structure.
    """
    print("Loading action relevance estimator: optical-flow clip activity")
    return OpticalFlowActionEstimator()


def run_action_recognition(action_clips: list[tuple[float, list[Any]]], model: OpticalFlowActionEstimator) -> list[dict]:
    """Estimate clip-level Action Relevance Score (ARS)."""
    results: list[dict] = []
    print(f"Estimating action relevance for {len(action_clips)} clips...")

    for start_sec, frames in tqdm(action_clips, desc="Stage 3 - action relevance"):
        ars, action_label = model.score_clip(frames)
        results.append(
            {
                "start_sec": float(start_sec),
                "ars": float(ars),
                "action_label": action_label,
            }
        )

    return results
