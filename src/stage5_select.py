"""Stage 5: convert highlight scores into segments and exported videos."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from config import MERGE_GAP_SEC, OUTPUT_HIGHLIGHTS, SUMMARY_RATIO


def scores_to_segments(
    df: pd.DataFrame,
    score_col: str = "hs_smooth",
    flag_col: str = "is_highlight",
    time_col: str = "timestamp",
) -> list[tuple[float, float, float]]:
    """Convert a Boolean highlight column into time segments."""
    if df.empty:
        return []

    df = df.sort_values(time_col).reset_index(drop=True)
    segments: list[tuple[float, float, float]] = []
    in_segment = False
    start_time = 0.0
    scores: list[float] = []

    timestamps = df[time_col].to_numpy(dtype=float)
    typical_step = float(np.median(np.diff(timestamps))) if len(timestamps) > 1 else 1.0
    typical_step = max(typical_step, 0.5)

    for _, row in df.iterrows():
        flag = bool(row[flag_col])
        timestamp = float(row[time_col])
        score = float(row[score_col])

        if flag and not in_segment:
            in_segment = True
            start_time = timestamp
            scores = [score]
        elif flag and in_segment:
            scores.append(score)
        elif not flag and in_segment:
            end_time = timestamp
            segments.append((start_time, end_time, float(np.mean(scores))))
            in_segment = False

    if in_segment:
        end_time = float(df[time_col].iloc[-1]) + typical_step
        segments.append((start_time, end_time, float(np.mean(scores))))

    return [(max(0.0, s), max(s + 0.1, e), sc) for s, e, sc in segments]


def merge_close_segments(
    segments: list[tuple[float, float, float]],
    merge_gap: float = MERGE_GAP_SEC,
) -> list[tuple[float, float, float]]:
    """Merge adjacent highlight segments if they are close together."""
    if not segments:
        return []

    ordered = sorted(segments, key=lambda x: x[0])
    merged = [list(ordered[0])]

    for start, end, score in ordered[1:]:
        gap = start - merged[-1][1]
        if gap <= merge_gap:
            old_len = max(merged[-1][1] - merged[-1][0], 0.01)
            new_len = max(end - start, 0.01)
            merged[-1][1] = max(merged[-1][1], end)
            merged[-1][2] = (merged[-1][2] * old_len + score * new_len) / (old_len + new_len)
        else:
            merged.append([start, end, score])

    return [(float(s), float(e), float(sc)) for s, e, sc in merged]


def pick_best(
    segments: list[tuple[float, float, float]],
    duration: float,
    summary_ratio: float = SUMMARY_RATIO,
) -> list[tuple[float, float, float]]:
    """Rank by score and keep the best segments up to the summary target."""
    if not segments:
        return []

    target_seconds = max(1.0, float(duration) * summary_ratio)
    ranked = sorted(segments, key=lambda s: s[2], reverse=True)
    selected: list[tuple[float, float, float]] = []
    total = 0.0

    for segment in ranked:
        length = max(0.0, segment[1] - segment[0])
        if length <= 0:
            continue
        if selected and total + length > target_seconds * 1.25:
            continue
        selected.append(segment)
        total += length
        if total >= target_seconds:
            break

    return sorted(selected, key=lambda s: s[0])


def write_output_video(
    video_path: str | Path,
    highlights: list[tuple[float, float, float]],
    suffix: str = "_highlights",
) -> str | None:
    """Write a video containing only the selected highlight segments."""
    if not highlights:
        return None

    video_path = Path(video_path)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    OUTPUT_HIGHLIGHTS.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_HIGHLIGHTS / f"{video_path.stem}{suffix}.mp4"

    writer = cv2.VideoWriter(
        str(out_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )

    keep = set()
    for start, end, _ in highlights:
        start_frame = max(0, int(start * fps))
        end_frame = min(total_frames, int(end * fps)) if total_frames else int(end * fps)
        keep.update(range(start_frame, end_frame))

    frame_idx = 0
    print(f"Writing {len(keep)} frames to {out_path.name}...")
    with tqdm(total=total_frames if total_frames else None, desc="Stage 5 - exporting video") as bar:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx in keep:
                writer.write(frame)
            frame_idx += 1
            bar.update(1)

    cap.release()
    writer.release()
    print(f"Saved highlight video: {out_path}")
    return str(out_path)


def run_selection(
    score_df: pd.DataFrame,
    duration: float,
    video_path: str | Path | None = None,
    score_col: str = "hs_smooth",
    suffix: str = "_highlights",
    merge_gap: float = MERGE_GAP_SEC,
    summary_ratio: float = SUMMARY_RATIO,
) -> dict:
    """Convert scores to selected segments and optionally export a video."""
    raw = scores_to_segments(score_df, score_col=score_col)
    merged = merge_close_segments(raw, merge_gap=merge_gap)
    best = pick_best(merged, duration=duration, summary_ratio=summary_ratio)

    print(f"Segments: {len(raw)} raw -> {len(merged)} merged -> {len(best)} selected")

    output_video = None
    if video_path is not None and best:
        output_video = write_output_video(video_path, best, suffix=suffix)

    return {
        "raw_segments": raw,
        "merged_segments": merged,
        "highlights": best,
        "output_video": output_video,
    }
