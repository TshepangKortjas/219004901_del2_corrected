"""Central configuration for HighlightAI.

The values in this file define the experiment setup and make the run easy
to inspect and repeat.
"""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent

# Input / output folders
DATA_RAW = PROJECT_DIR / "data" / "raw"
DATA_LABELS = PROJECT_DIR / "data" / "labels"
OUTPUT_SCORES = PROJECT_DIR / "outputs" / "scores"
OUTPUT_PLOTS = PROJECT_DIR / "outputs" / "plots"
OUTPUT_HIGHLIGHTS = PROJECT_DIR / "outputs" / "highlights"
OUTPUT_METRICS = PROJECT_DIR / "outputs" / "metrics"
OUTPUT_OPTIMIZATION = PROJECT_DIR / "outputs" / "optimization"
MODELS_DIR = PROJECT_DIR / "models"

# Video sampling
DETECTION_FPS = 1
ACTION_FPS = 4
CLIP_SECONDS = 2

# Image sizes
YOLO_SIZE = 416
ACTION_SIZE = 224
MOTION_BASELINE_SIZE = 224

# YOLO object detection
YOLO_MODEL = "yolov8n.pt"
YOLO_CONF = 0.30
SPORT_CLASSES = {
    0: "person",
    32: "sports ball",
    38: "tennis racket",
}

# Pipeline 1: object + action + scoring
ORS_ALPHA = 0.4
ORS_BETA = 0.4
ORS_GAMMA = 0.2
LAMBDA = 0.5
GAUSSIAN_SIGMA = 2.0
HIGHLIGHT_TOP_K = 0.15
MERGE_GAP_SEC = 3.0
SUMMARY_RATIO = 0.15

# Pipeline 2: low-level motion baseline
MOTION_SAMPLE_FPS = 1
MOTION_GAUSSIAN_SIGMA = 2.0
MOTION_TOP_K = 0.15

# Metrics
METRIC_FPS = 1

# Parameter optimisation search space
OPT_LAMBDAS = [0.3, 0.5, 0.7]
OPT_TOP_KS = [0.10, 0.15, 0.20]
OPT_SIGMAS = [1.0, 2.0, 3.0]
OPT_MERGE_GAPS = [2.0, 3.0, 5.0]


def ensure_directories() -> None:
    """Create the required project directories if they do not exist."""
    for path in [
        DATA_RAW,
        DATA_LABELS,
        OUTPUT_SCORES,
        OUTPUT_PLOTS,
        OUTPUT_HIGHLIGHTS,
        OUTPUT_METRICS,
        OUTPUT_OPTIMIZATION,
        MODELS_DIR,
    ]:
        path.mkdir(parents=True, exist_ok=True)
