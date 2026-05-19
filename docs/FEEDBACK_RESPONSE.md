# Feedback Response Summary

This corrected version directly addresses the feedback received after the first demonstration.

## Added Pipeline 2

A second pipeline was added:

- **Pipeline 1:** Object detection + action relevance + scoring + highlight selection.
- **Pipeline 2:** Motion-energy baseline using frame-to-frame grayscale difference.

This fixes the missing second pipeline and provides a fair baseline for comparison.

## Clarified YOLO Usage

YOLOv8n is now clearly used only for object detection. It detects people, sports balls, and tennis rackets. It is not used for action detection.

Action relevance is estimated separately using short clip temporal activity.

## Added Metrics

When manual ground-truth labels are supplied, the project computes:

- precision;
- recall;
- F1-score;
- summary ratio;
- selected seconds;
- number of selected segments.

## Added Benchmark / Comparison

The project now compares Pipeline 1 against Pipeline 2 using the same video, similar selection rules, and optional manual labels.

## Added Parameter Optimisation

When labels are supplied, the project can run a grid search over:

- lambda;
- top-k percentage;
- smoothing sigma;
- merge gap.

The optimisation results are saved to `outputs/optimization/`.

## Added Algorithm Details

The code and README now explicitly define:

- ORS formula;
- HS formula;
- motion baseline formula;
- smoothing;
- top-k selection;
- segment merging;
- metric calculation.
