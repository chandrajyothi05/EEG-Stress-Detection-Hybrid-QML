"""Recording history from the documented FastAPI endpoint."""

from __future__ import annotations

import os
from collections.abc import Mapping

import streamlit as st

from demo.ui.api_client import DemoApiClient, DemoApiError

DEFAULT_API_URL = "http://127.0.0.1:8000"
HISTORY_SESSION_KEY = "eeg_demo_history_rows"


def _client() -> DemoApiClient:
    return DemoApiClient(
        os.environ.get("EEG_DEMO_API_URL", DEFAULT_API_URL),
        timeout_s=8.0,
    )


def _load_history() -> None:
    st.session_state.pop(HISTORY_SESSION_KEY, None)
    client = _client()
    try:
        response = client.recordings()
    except DemoApiError as exc:
        st.error("Could not load recording history.")
        st.text(str(exc))
        return
    finally:
        client.close()

    rows = response.get("recordings") if isinstance(response, Mapping) else response
    if not isinstance(rows, list):
        st.error(
            "History response must be a list or contain a recordings list."
        )
        return
    st.session_state[HISTORY_SESSION_KEY] = rows


def render() -> None:
    st.title("Recording history")
    st.caption(
        "Browse recording metadata returned by the configured backend."
    )
    st.markdown(
        '<div class="eeg-panel"><div class="eeg-kicker">BACKEND ARCHIVE</div>'
        "<p>Saved recording metadata is loaded from "
        "<code>GET /api/recordings</code>.</p></div>",
        unsafe_allow_html=True,
    )

    if st.button("Refresh recording history", type="primary"):
        _load_history()

    if HISTORY_SESSION_KEY not in st.session_state:
        st.info("Select refresh to request saved recordings from the backend.")
        return

    rows = st.session_state[HISTORY_SESSION_KEY]
    if not rows:
        st.info("The backend returned no saved recordings.")
    elif all(isinstance(row, Mapping) for row in rows):
        st.dataframe(
            [dict(row) for row in rows],
            hide_index=True,
            use_container_width=True,
        )
    else:
        st.json(rows)
