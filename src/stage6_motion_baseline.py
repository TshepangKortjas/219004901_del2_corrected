"""Pipeline 2: low-level motion-energy baseline.

This is the required second pipeline. It does not use YOLO or action scoring.
It selects highlight candidates using global frame-to-frame visual change.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from tqdm import tqdm

from config import MOTION_BASELINE_SIZE, MOTION_GAUSSIAN_SIGMA, MOTION_SAMPLE_FPS, MOTION_TOP_K


def compute_motion_baseline_scores(
    video_path: str | Path,
    sample_fps: int = MOTION_SAMPLE_FPS,
    frame_size: int = MOTION_BASELINE_SIZE,
    sigma: float = MOTION_GAUSSIAN_SIGMA,
    top_k: float = MOTION_TOP_K,
) -> tuple[pd.DataFrame, float]:
    """Compute baseline scores from grayscale frame differences."""
    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = total_frames / fps if total_frames else 0.0
    skip = max(1, int(round(fps / max(sample_fps, 1))))

    prev_gray = None
    rows: list[dict] = []
    frame_idx = 0

    print("Running Pipeline 2: motion-energy baseline...")
    with tqdm(total=total_frames if total_frames else None, desc="Pipeline 2 - motion baseline") as bar:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if frame_idx % skip == 0:
                timestamp = frame_idx / fps
                resized = cv2.resize(frame, (frame_size, frame_size))
                gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

                if prev_gray is None:
                    motion_raw = 0.0
                else:
                    diff = cv2.absdiff(gray, prev_gray)
                    motion_raw = float(np.mean(diff) / 255.0)

                rows.append({"timestamp": timestamp, "motion_raw": motion_raw})
                prev_gray = gray

            frame_idx += 1
            bar.update(1)

    cap.release()

    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError("No frames were sampled for the motion baseline.")

    smooth_sigma = max(0.01, sigma * max(sample_fps, 1))
    df["motion_smooth"] = gaussian_filter1d(df["motion_raw"].to_numpy(), sigma=smooth_sigma)
    cutoff = float(np.percentile(df["motion_smooth"], (1.0 - top_k) * 100.0))
    df["is_highlight"] = df["motion_smooth"] >= cutoff
    df["pipeline"] = "pipeline_2_motion_baseline"

    print(f"Motion threshold={cutoff:.4f} | selected={int(df['is_highlight'].sum())}/{len(df)} samples")
    return df, duration
