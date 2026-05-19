"""Streamlit interface for HighlightAI two-pipeline prototype."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import DATA_LABELS, DATA_RAW, ensure_directories
from core.formatting import format_segment
from core.pipeline_runner import run_full_experiment
from core.state import init_state
from ui.styles import apply_styles


def save_upload(uploaded_file, target_dir: Path) -> Path:
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = target_dir / uploaded_file.name
    with open(target_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    return target_path


def show_segments(title: str, segments) -> None:
    st.subheader(title)
    if not segments:
        st.info("No highlight segments selected.")
        return
    for idx, segment in enumerate(segments, 1):
        st.write(f"{idx}. {format_segment(segment)}")


def main() -> None:
    st.set_page_config(page_title="HighlightAI", layout="wide")
    apply_styles(st)
    init_state(st)
    ensure_directories()

    st.title("HighlightAI")
    st.caption("Two-pipeline sport highlight extraction prototype")

    video_file = st.file_uploader("Upload sport video", type=["mp4", "avi", "mov", "mkv"])
    label_file = st.file_uploader("Optional: upload manual labels CSV for metrics", type=["csv"])
    run_optimization = st.checkbox("Run parameter optimisation if labels are provided", value=False)

    if st.button("Run two-pipeline experiment", type="primary", disabled=video_file is None):
        try:
            video_path = save_upload(video_file, DATA_RAW)
            labels_path = None
            if label_file is not None:
                labels_path = save_upload(label_file, DATA_LABELS)

            with st.status("Running HighlightAI experiment...", expanded=True) as status:
                def emit(message: str) -> None:
                    st.write(message)

                result = run_full_experiment(
                    video_path=video_path,
                    labels_path=labels_path,
                    run_optimization=run_optimization,
                    emit=emit,
                )
                status.update(label="Experiment complete", state="complete")

            st.session_state.last_result = result
            st.session_state.has_run = True
            st.session_state.error = None
        except Exception as exc:  # noqa: BLE001
            st.session_state.error = str(exc)
            st.error(f"Error: {exc}")

    if st.session_state.error:
        st.error(st.session_state.error)

    if not st.session_state.has_run:
        st.info("Upload a video and click Run to generate both pipelines, comparison outputs, and optional metrics.")
        return

    result = st.session_state.last_result
    p1 = result["pipeline1"]
    p2 = result["pipeline2"]

    st.divider()
    st.subheader("Run Summary")
    c1, c2, c3 = st.columns(3)
    c1.metric("Video duration", f"{result['duration']:.1f}s")
    c2.metric("Pipeline 1 segments", len(p1["selection"]["highlights"]))
    c3.metric("Pipeline 2 segments", len(p2["selection"]["highlights"]))

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "Comparison",
        "Pipeline 1",
        "Pipeline 2",
        "Metrics",
        "Output files",
    ])

    with tab1:
        st.subheader("Pipeline comparison")
        st.image(result["comparison_plot"], use_column_width=True)
        st.write("Pipeline 1 uses object evidence + action relevance + Highlight Score.")
        st.write("Pipeline 2 is a low-level motion-energy baseline used for comparison.")

    with tab2:
        st.image(p1["plot"], use_column_width=True)
        show_segments("Pipeline 1 selected segments", p1["selection"]["highlights"])
        st.dataframe(p1["scores"].head(80), use_container_width=True)
        if p1["selection"]["output_video"]:
            st.video(p1["selection"]["output_video"])

    with tab3:
        st.image(p2["plot"], use_column_width=True)
        show_segments("Pipeline 2 selected segments", p2["selection"]["highlights"])
        st.dataframe(p2["scores"].head(80), use_container_width=True)
        if p2["selection"]["output_video"]:
            st.video(p2["selection"]["output_video"])

    with tab4:
        metrics = result.get("metrics")
        if isinstance(metrics, pd.DataFrame):
            st.dataframe(metrics, use_container_width=True)
        else:
            st.info("No manual labels were provided, so precision/recall/F1 were not computed.")
            if result.get("label_template"):
                st.write(f"Label template: `{result['label_template']}`")

        optimisation = result.get("optimization")
        if isinstance(optimisation, pd.DataFrame):
            st.subheader("Parameter optimisation results")
            st.dataframe(optimisation.head(20), use_container_width=True)

    with tab5:
        st.write("Pipeline 1 CSV:", p1["csv"])
        st.write("Pipeline 2 CSV:", p2["csv"])
        st.write("Pipeline 1 table:", p1["tables"])
        st.write("Pipeline 2 table:", p2["tables"])
        st.write("Pipeline comparison plot:", result["comparison_plot"])


if __name__ == "__main__":
    main()
