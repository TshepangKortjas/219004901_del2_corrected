"""Command-line entry point for HighlightAI."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core.pipeline_runner import run_full_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description="Run HighlightAI two-pipeline experiment.")
    parser.add_argument("--video", required=True, help="Path to the input sport video.")
    parser.add_argument("--labels", default=None, help="Optional CSV with manual labels: start,end,label")
    parser.add_argument("--optimize", action="store_true", help="Run parameter optimisation when labels are provided.")
    args = parser.parse_args()

    result = run_full_experiment(
        video_path=Path(args.video),
        labels_path=Path(args.labels) if args.labels else None,
        run_optimization=args.optimize,
    )

    print("\n=== OUTPUT SUMMARY ===")
    print(f"Pipeline 1 video: {result['pipeline1']['selection']['output_video']}")
    print(f"Pipeline 2 video: {result['pipeline2']['selection']['output_video']}")
    print(f"Pipeline comparison plot: {result['comparison_plot']}")
    print(f"Pipeline 1 CSV: {result['pipeline1']['csv']}")
    print(f"Pipeline 2 CSV: {result['pipeline2']['csv']}")
    if result.get("metrics") is not None:
        print("\n=== METRICS ===")
        print(result["metrics"].to_string(index=False))
    else:
        print("\nNo metrics computed because no manual label file was supplied.")
        print("Use data/labels/manual_labels_template.csv as a starting point.")


if __name__ == "__main__":
    main()
