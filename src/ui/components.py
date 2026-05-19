"""Reusable Streamlit UI components."""
from core.formatting import format_segment


def show_segments(st, title, segments):
    st.subheader(title)
    if not segments:
        st.info("No selected segments.")
        return
    for i, seg in enumerate(segments, 1):
        st.write(f"{i}. {format_segment(seg)}")


def show_metrics_table(st, metrics_df):
    if metrics_df is None or metrics_df.empty:
        st.info("No metric table available. Add manual labels to compute precision, recall, and F1.")
    else:
        st.dataframe(metrics_df, use_container_width=True)
