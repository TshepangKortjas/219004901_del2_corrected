"""Stage 2: YOLO object detection and Object Relevance Score (ORS)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm

from config import (
    BASE_DIR,
    MODELS_DIR,
    ORS_ALPHA,
    ORS_BETA,
    ORS_GAMMA,
    SPORT_CLASSES,
    YOLO_CONF,
    YOLO_MODEL,
)


def _resolve_yolo_path() -> str:
    candidates = [BASE_DIR / YOLO_MODEL, MODELS_DIR / YOLO_MODEL, Path(YOLO_MODEL)]
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    # If no local file exists, Ultralytics can try to fetch the named model.
    return YOLO_MODEL


def load_yolo() -> Any:
    """Load YOLOv8n for object detection.

    YOLO is used only for object detection, not for action recognition.
    """
    from ultralytics import YOLO

    model_path = _resolve_yolo_path()
    print(f"Loading YOLO model: {model_path}")
    return YOLO(model_path)


def compute_ors(n_person: int, sport_object_present: bool, mean_conf: float) -> float:
    """Compute Object Relevance Score.

    ORS = alpha * player_score + beta * object_score + gamma * confidence_score.
    The result is clipped to [0, 1].
    """
    player_score = min(max(n_person, 0) / 10.0, 1.0)
    object_score = 1.0 if sport_object_present else 0.0
    confidence_score = float(np.clip(mean_conf, 0.0, 1.0))
    ors = ORS_ALPHA * player_score + ORS_BETA * object_score + ORS_GAMMA * confidence_score
    return float(np.clip(ors, 0.0, 1.0))


def run_detection(detection_frames: list[tuple[float, Any]], model: Any, conf: float = YOLO_CONF) -> list[dict]:
    """Run YOLO object detection and return timestamped ORS records."""
    results: list[dict] = []
    print(f"Running object detection on {len(detection_frames)} sampled frames...")

    for timestamp, frame in tqdm(detection_frames, desc="Stage 2 - object detection"):
        yolo_results = model(frame, conf=conf, verbose=False)

        n_person = 0
        sport_object_present = False
        confidences: list[float] = []
        labels: list[str] = []

        for result in yolo_results:
            if result.boxes is None:
                continue
            for box in result.boxes:
                class_id = int(box.cls[0])
                confidence = float(box.conf[0])
                if class_id not in SPORT_CLASSES:
                    continue

                class_name = SPORT_CLASSES[class_id]
                labels.append(class_name)
                confidences.append(confidence)

                if class_id == 0:
                    n_person += 1
                else:
                    sport_object_present = True

        mean_conf = float(np.mean(confidences)) if confidences else 0.0
        ors = compute_ors(n_person, sport_object_present, mean_conf)

        results.append(
            {
                "timestamp": float(timestamp),
                "ors": ors,
                "n_person": int(n_person),
                "sport_object_present": bool(sport_object_present),
                "mean_conf": mean_conf,
                "labels": ",".join(sorted(set(labels))),
            }
        )

    return results
