"""Simple Streamlit styling."""

def apply_styles(st):
    st.markdown(
        """
        <style>
        .block-container { padding-top: 1.2rem; padding-bottom: 2rem; max-width: 1100px; }
        .small-note { color: #555; font-size: 0.92rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )
