"""Create readable HTML and PNG tables from score CSV files."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from config import OUTPUT_SCORES


def seconds_to_mmss(seconds: float) -> str:
    seconds = max(0, int(round(float(seconds))))
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


def save_score_table(csv_path: str | Path, max_rows: int = 80) -> dict:
    csv_path = Path(csv_path)
    df = pd.read_csv(csv_path)
    base = csv_path.stem
    OUTPUT_SCORES.mkdir(parents=True, exist_ok=True)

    display = df.copy()
    if "timestamp" in display.columns:
        display.insert(1, "time", display["timestamp"].apply(seconds_to_mmss))
    for col in display.select_dtypes(include="number").columns:
        display[col] = display[col].round(3)

    html_path = OUTPUT_SCORES / f"{base}_table.html"
    display.to_html(html_path, index=False)

    image_path = OUTPUT_SCORES / f"{base}_table.png"
    shown = display.head(max_rows)
    fig_height = max(2.5, min(18, 0.35 * len(shown) + 1.5))
    fig, ax = plt.subplots(figsize=(12, fig_height))
    ax.axis("off")
    table = ax.table(
        cellText=shown.astype(str).values,
        colLabels=shown.columns,
        cellLoc="center",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(7)
    table.scale(1, 1.2)
    fig.tight_layout()
    fig.savefig(image_path, dpi=160)
    plt.close(fig)

    return {"html": str(html_path), "image": str(image_path)}
