from pathlib import Path

import streamlit as st


def render() -> None:
    st.title("Model architecture")
    st.caption(
        "Explore the research pipeline configuration. EEGMAT values are "
        "script settings; EEGMAT inference is not verified in the demo backend."
    )

    diagram_path = Path(__file__).resolve().parents[1] / "components" / "pipeline.html"
    if not diagram_path.is_file():
        st.error(f"Architecture diagram is missing: {diagram_path}")
        return

    st.components.v1.html(
        diagram_path.read_text(encoding="utf-8"),
        height=1580,
        scrolling=True,
    )
