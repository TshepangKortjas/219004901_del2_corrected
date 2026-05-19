"""Small state helpers used by the Streamlit interface."""

def init_state(st):
    defaults = {
        "has_run": False,
        "last_result": None,
        "error": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value
