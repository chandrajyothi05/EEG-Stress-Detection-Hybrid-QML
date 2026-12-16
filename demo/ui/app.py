"""Streamlit entry point for the Phase A research-dashboard shell."""

from __future__ import annotations

import streamlit as st

from demo.ui import theme
from demo.ui.views import (
    analyze,
    architecture,
    datasets,
    explainability,
    history,
    limitations,
    methodology,
    model_card,
    overview,
    results,
)

PAGES = {
    "Overview": overview.render,
    "Methodology": methodology.render,
    "Datasets": datasets.render,
    "Architecture": architecture.render,
    "Results": results.render,
    "Explainability": explainability.render,
    "Limitations": limitations.render,
    "Analyze": analyze.render,
    "History": history.render,
    "Model card": model_card.render,
}


def main() -> None:
    st.set_page_config(
        page_title="EEG Stress Detection using Hybrid Quantum Machine Learning",
        page_icon="◈",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    theme.inject_theme()
    st.markdown(
        '<div class="eeg-kicker">EEG STRESS DETECTION USING HYBRID QUANTUM '
        "MACHINE LEARNING</div>",
        unsafe_allow_html=True,
    )
    selected_page = st.radio(
        "Navigate",
        tuple(PAGES),
        horizontal=True,
        label_visibility="collapsed",
    )
    PAGES[selected_page]()
    theme.render_footer()


if __name__ == "__main__":
    main()
