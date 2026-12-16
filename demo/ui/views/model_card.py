"""Source-tagged model notes and backend-provided model metadata."""

from __future__ import annotations

import os

import streamlit as st

from demo.ui import content
from demo.ui.api_client import DemoApiClient, DemoApiError

DEFAULT_API_URL = "http://127.0.0.1:8000"
MODELS_SESSION_KEY = "eeg_demo_model_metadata"


def _client() -> DemoApiClient:
    return DemoApiClient(
        os.environ.get("EEG_DEMO_API_URL", DEFAULT_API_URL),
        timeout_s=8.0,
    )


def _render_source_tagged(item: dict[str, str]) -> None:
    st.write(item["text"])
    st.caption(f"Source: {item['source']}")


def _load_model_metadata() -> None:
    client = _client()
    try:
        models = client.models()
    except DemoApiError as exc:
        st.error("Could not load model metadata.")
        st.text(str(exc))
        return
    finally:
        client.close()
    st.session_state[MODELS_SESSION_KEY] = models


def render() -> None:
    st.title("Model card")
    st.caption(
        "Research context is documented here; model metadata comes from the API."
    )

    st.subheader("Scope and approach")
    for item in content.OVERVIEW[:2]:
        st.write(item["text"])
        st.caption(f"Source: {item['source']}")

    st.subheader("Evaluation protocol")
    for item in (content.METHODOLOGY[0], content.METHODOLOGY[1]):
        st.subheader(item["heading"])
        st.write(item["text"])
        st.caption(f"Source: {item['source']}")

    st.subheader("Dataset configuration")
    st.dataframe(
        [
            {
                "Dataset": item["dataset"],
                "Configured channels": item["configured_channels"],
                "Configured sampling rate (Hz)": item[
                    "configured_sampling_rate_hz"
                ],
                "Source": item["source"],
            }
            for item in content.DATASET_FACTS
        ],
        hide_index=True,
        use_container_width=True,
    )
    for item in content.DATASET_FACTS:
        st.caption(f"{item['dataset']}: {item['note']} Source: {item['source']}")

    st.subheader("Limitations")
    for item in content.LIMITATIONS:
        _render_source_tagged(item)

    st.subheader("Backend model metadata")
    st.caption("Metadata is requested from GET /api/models.")
    if st.button("Refresh model metadata", type="primary"):
        _load_model_metadata()

    if MODELS_SESSION_KEY in st.session_state:
        st.json(st.session_state[MODELS_SESSION_KEY])
    else:
        st.info("Select refresh to request current model metadata from the backend.")
