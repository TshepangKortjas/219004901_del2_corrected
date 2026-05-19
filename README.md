# HighlightAI: Two-Pipeline Sport Highlight Extraction Prototype

## Overview

HighlightAI is a sport video highlight extraction prototype for the Biometrics (IT28X07) practical project. It processes an uploaded sport video and generates candidate highlight segments using two pipelines:

1. **Pipeline 1: Object + Action + Scoring + Highlight Selection**
2. **Pipeline 2: Motion-Energy Baseline**

The project fits the Human-Centred Video Understanding and Summarisation theme because it identifies important human-centred events in sport video. It does not claim production-level or benchmark-level accuracy unless manual labels are provided and metrics are computed.

---

## Project Structure

```text
219004901_del2/
├── src/                    # all source code
├── dist/                   # executable launcher scripts
├── ss/                     # slideshow
├── vid/                    # optional demo video folder
├── data/
│   ├── raw/                # input videos
│   └── labels/             # manual label CSV files
├── outputs/
│   ├── scores/             # CSV scores and tables
│   ├── plots/              # graphs
│   ├── highlights/         # generated highlight videos
│   ├── metrics/            # precision/recall/F1 comparison
│   └── optimization/       # parameter optimisation results
├── models/                 # optional model weights
├── requirements.txt
└── README.md
```

---

## Main Objective

The system demonstrates a working, explainable, and comparable highlight extraction experiment that can:

1. Accept a sport video as input.
2. Extract timestamped frames and short clips.
3. Run Pipeline 1 using object detection, action relevance, and Highlight Score.
4. Run Pipeline 2 using motion-energy baseline scoring.
5. Export highlight videos from both pipelines.
6. Generate score CSVs, graphs, tables, timestamps, and comparison outputs.
7. Compute precision, recall, and F1 when manual labels are supplied.
8. Run simple parameter optimisation when labels are supplied.

---

## Installation and Setup

Open CMD in the project folder:

```cmd
cd C:\Users\kortj\Downloads\219004901_del2\219004901_del2
```

Create a virtual environment:

```cmd
python -m venv venv
```

Activate the virtual environment:

```cmd
venv\Scripts\activate.bat
```

Install dependencies:

```cmd
python -m pip install -r requirements.txt
```

---

## Running the Streamlit App

From the project root:

```cmd
cd src
streamlit run app.py
```

The app opens at:

```text
http://localhost:8501
```

---

## Running from Command Line

Run both pipelines without the GUI:

```cmd
cd src
python main.py --video ..\data\raw\your_video.mp4
```

Run with manual labels and parameter optimisation:

```cmd
python main.py --video ..\data\raw\your_video.mp4 --labels ..\data\labels\manual_labels.csv --optimize
```

Manual label format:

```csv
start,end,label
10,15,highlight
35,42,highlight
70,78,highlight
```

---

## Pipeline Summary

### Pipeline 1: Object + Action + Scoring + Highlight Selection

Pipeline 1 is the semantic/explainable pipeline.

- `stage1_extract.py`: extracts timestamped frames and 2-second clips.
- `stage2_detect.py`: uses YOLOv8n for object detection only.
- `stage3_action.py`: estimates action relevance from short clips using optical-flow activity.
- `stage4_score.py`: combines ORS and ARS into Highlight Score.
- `stage5_select.py`: selects, merges, and exports highlight segments.

Object Relevance Score:

```text
ORS = 0.4 × player_score + 0.4 × sport_object_score + 0.2 × confidence_score
```

Highlight Score:

```text
HS = 0.5 × ORS + 0.5 × ARS
```

Decision rule:

```text
Select top 15% of smoothed Highlight Score values, then merge nearby segments within 3 seconds.
```

### Pipeline 2: Motion-Energy Baseline

Pipeline 2 is the comparison baseline.

- It samples frames from the same video.
- Converts frames to grayscale.
- Computes frame-to-frame visual change.
- Smooths the motion score.
- Selects the top 15% of smoothed motion scores.
- Exports a separate baseline highlight video.

Motion baseline score:

```text
M(t) = mean absolute pixel difference between consecutive grayscale frames
```

---

## Main Configuration

Important settings are stored in:

```text
src/config.py
```

Key values:

```text
DETECTION_FPS = 1
ACTION_FPS = 4
YOLO_SIZE = 416
ACTION_SIZE = 224
YOLO_CONF = 0.30
LAMBDA = 0.5
HIGHLIGHT_TOP_K = 0.15
MERGE_GAP_SEC = 3.0
MOTION_TOP_K = 0.15
```

---

## Outputs

After a successful run, the project generates:

```text
outputs/scores/       # Pipeline 1 and Pipeline 2 CSVs and tables
outputs/plots/        # Pipeline 1 graph, Pipeline 2 graph, comparison graph
outputs/highlights/   # Pipeline 1 and Pipeline 2 highlight videos
outputs/metrics/      # metrics comparison if labels are provided
outputs/optimization/ # parameter optimisation if labels are provided
```

---

## Notes

- YOLOv8n is used for object detection only.
- Action relevance is estimated separately from short clips.
- Pipeline 2 exists as a baseline to make comparison possible.
- Precision, recall, and F1 require manual ground-truth labels.
- `data/labels/manual_labels_template.csv` is included as a starting point.
