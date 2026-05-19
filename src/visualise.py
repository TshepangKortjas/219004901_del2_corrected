"""Plot score timelines and selected highlight regions."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from config import OUTPUT_PLOTS


def _shade_segments(ax, segments, color="0.85"):
    for start, end, _ in segments:
        ax.axvspan(start, end, alpha=0.25, color=color)


def plot_semantic_scores(df: pd.DataFrame, highlights, title: str) -> str:
    OUTPUT_PLOTS.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_PLOTS / f"{title}_pipeline1_scores.png"

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(df["timestamp"], df["ors"], label="ORS")
    ax.plot(df["timestamp"], df["ars"], label="ARS")
    ax.plot(df["timestamp"], df["hs_raw"], label="Raw HS")
    ax.plot(df["timestamp"], df["hs_smooth"], label="Smoothed HS", linewidth=2)
    _shade_segments(ax, highlights)
    ax.set_title("Pipeline 1: Object + Action + Highlight Score")
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return str(out_path)


def plot_motion_scores(df: pd.DataFrame, highlights, title: str) -> str:
    OUTPUT_PLOTS.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_PLOTS / f"{title}_pipeline2_motion_scores.png"

    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(df["timestamp"], df["motion_raw"], label="Raw motion")
    ax.plot(df["timestamp"], df["motion_smooth"], label="Smoothed motion", linewidth=2)
    _shade_segments(ax, highlights)
    ax.set_title("Pipeline 2: Motion-Energy Baseline")
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Motion score")
    ax.set_ylim(0, max(0.1, float(df["motion_smooth"].max()) * 1.2))
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return str(out_path)


def plot_pipeline_comparison(p1_df: pd.DataFrame, p2_df: pd.DataFrame, title: str) -> str:
    OUTPUT_PLOTS.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_PLOTS / f"{title}_pipeline_comparison.png"

    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(p1_df["timestamp"], p1_df["hs_smooth"], label="Pipeline 1: smoothed HS", linewidth=2)
    ax.plot(p2_df["timestamp"], p2_df["motion_smooth"], label="Pipeline 2: smoothed motion", linewidth=2)
    ax.set_title("Pipeline Comparison")
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Normalised score")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return str(out_path)
