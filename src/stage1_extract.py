"""Stage 1: read a video and extract timestamped frames and short clips."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
from tqdm import tqdm

from config import ACTION_FPS, ACTION_SIZE, CLIP_SECONDS, DETECTION_FPS, YOLO_SIZE


@dataclass
class ExtractedVideoData:
    detection_frames: list[tuple[float, Any]]
    action_clips: list[tuple[float, list[Any]]]
    fps: float
    duration: float
    total_frames: int

    def as_dict(self) -> dict:
        return {
            "detection_frames": self.detection_frames,
            "action_clips": self.action_clips,
            "fps": self.fps,
            "duration": self.duration,
            "total_frames": self.total_frames,
        }


def _safe_video_fps(cap: cv2.VideoCapture) -> float:
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
    return fps if fps > 0 else 25.0


def extract_frames(
    video_path: str | Path,
    detection_fps: int = DETECTION_FPS,
    action_fps: int = ACTION_FPS,
    yolo_size: int = YOLO_SIZE,
    action_size: int = ACTION_SIZE,
    clip_seconds: int = CLIP_SECONDS,
) -> dict:
    """Extract frames for object detection and short clips for action relevance.

    Returns timestamped data so that later stages can map detections and scores
    back to the original video timeline.
    """
    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open video: {video_path}")

    fps = _safe_video_fps(cap)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = total_frames / fps if total_frames else 0.0

    det_skip = max(1, int(round(fps / max(detection_fps, 1))))
    act_skip = max(1, int(round(fps / max(action_fps, 1))))

    detection_frames: list[tuple[float, Any]] = []
    action_frames: list[tuple[float, Any]] = []

    print(f"Video: {video_path.name} | duration={duration:.1f}s | fps={fps:.2f}")
    print(f"Sampling: detection={detection_fps} fps | action={action_fps} fps")

    frame_idx = 0
    progress_total = total_frames if total_frames > 0 else None
    with tqdm(total=progress_total, desc="Stage 1 - extracting frames") as bar:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            timestamp = frame_idx / fps

            if frame_idx % det_skip == 0:
                resized = cv2.resize(frame, (yolo_size, yolo_size))
                detection_frames.append((timestamp, resized))

            if frame_idx % act_skip == 0:
                resized = cv2.resize(frame, (action_size, action_size))
                action_frames.append((timestamp, resized))

            frame_idx += 1
            bar.update(1)

    cap.release()

    frames_per_clip = max(2, int(action_fps * clip_seconds))
    action_clips: list[tuple[float, list[Any]]] = []
    for i in range(0, len(action_frames), frames_per_clip):
        batch = action_frames[i : i + frames_per_clip]
        if len(batch) >= 2:
            start_time = batch[0][0]
            clip_frames = [frame for _, frame in batch]
            action_clips.append((start_time, clip_frames))

    print(f"Detection frames: {len(detection_frames)}")
    print(f"Action clips: {len(action_clips)}")

    return ExtractedVideoData(
        detection_frames=detection_frames,
        action_clips=action_clips,
        fps=fps,
        duration=duration,
        total_frames=total_frames,
    ).as_dict()
