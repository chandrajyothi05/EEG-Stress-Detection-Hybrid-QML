"""Recording upload, automatic job polling, and backend-result presentation."""

from __future__ import annotations

import math
import os
import time
from collections.abc import Mapping
from typing import Any

import streamlit as st

from demo.ui import charts
from demo.ui.api_client import DemoApiClient, DemoApiError
from demo.ui.results import _result_details
from demo.ui.safety import (
    clear_active_recording,
    parse_upload_limit_mb,
    upload_exceeds_limit,
    validate_api_path_id,
)

DEFAULT_API_URL = "http://127.0.0.1:8000"
FINISHED_STATUSES = {"complete", "completed", "succeeded", "success"}
FAILED_STATUSES = {"failed", "error"}
POLL_INTERVAL_SECONDS = 2
FALLBACK_MAX_POLLS = 30


def _client() -> DemoApiClient:
    return DemoApiClient(
        os.environ.get("EEG_DEMO_API_URL", DEFAULT_API_URL),
        timeout_s=8.0,
    )


def _clear_selected_recording() -> None:
    clear_active_recording(st.session_state)
    st.session_state.pop("eeg_demo_result_recording_id", None)


def _render_job(job: Mapping[str, Any]) -> None:
    status = str(job.get("status", "unknown")).strip().lower()
    stage = job.get("stage")
    st.text(f"Job status: {status or 'unknown'}")
    if stage is None:
        st.caption("Stage: not provided by backend.")
    else:
        st.text(f"Current stage: {stage}")

    progress = job.get("progress")
    if (
        isinstance(progress, (int, float))
        and not isinstance(progress, bool)
        and math.isfinite(float(progress))
        and 0 <= float(progress) <= 1
    ):
        st.progress(float(progress), text=f"Backend progress: {progress:.0%}")
    elif status not in FINISHED_STATUSES | FAILED_STATUSES:
        st.caption("Progress: not provided by backend.")

    error = job.get("error")
    if status in FAILED_STATUSES:
        if error is not None:
            st.text(f"Backend error: {error}")
        else:
            st.error("The backend reported a failed job without an error message.")


def _save_job_and_fetch_result(
    client: DemoApiClient,
    job_id: str,
    recording_id: str,
) -> dict[str, Any]:
    job = client.job(job_id)
    st.session_state["eeg_demo_job"] = job
    status = str(job.get("status", "unknown")).strip().lower()
    if (
        status in FINISHED_STATUSES
        and st.session_state.get("eeg_demo_result_recording_id") != recording_id
    ):
        result = client.result(recording_id)
        st.session_state["eeg_demo_result"] = result
        st.session_state["eeg_demo_result_recording_id"] = recording_id
    return job


def _load_result_for_recording(recording_id: str) -> Mapping[str, Any] | None:
    current_result = st.session_state.get("eeg_demo_result")
    if (
        st.session_state.get("eeg_demo_result_recording_id") == recording_id
        and isinstance(current_result, Mapping)
    ):
        return current_result
    client = _client()
    try:
        result = client.result(recording_id)
    except DemoApiError as exc:
        st.error("Could not load the completed prediction.")
        st.text(str(exc))
        return None
    finally:
        client.close()
    st.session_state["eeg_demo_result"] = result
    st.session_state["eeg_demo_result_recording_id"] = recording_id
    return result


def _render_result(response: Mapping[str, Any]) -> None:
    try:
        details = _result_details(response)
    except DemoApiError as exc:
        st.error("Backend returned an unreadable prediction result.")
        st.text(str(exc))
        return

    st.subheader("Prediction result")
    st.caption("Label: rest vs task load (workload proxy)")
    label = details.get("label")
    if isinstance(label, bool) or label not in (0, 1):
        st.info("label: not provided by backend.")
    else:
        st.metric("Model output", "Rest" if label == 0 else "Task load")

    probability = details.get("mean_prob_task")
    probability_chart = charts.class_probability_figure(probability)
    st.markdown("#### Mean class probability")
    if probability_chart is None:
        st.info("mean_prob_task: not provided by backend.")
    else:
        st.plotly_chart(probability_chart, use_container_width=True)
        st.caption("Model probability is not presented as calibrated confidence.")

    vote_chart = charts.vote_figure(
        details.get("votes_rest"), details.get("votes_task")
    )
    st.markdown("#### Window votes")
    if vote_chart is None:
        st.info("votes_rest / votes_task: not provided by backend.")
    else:
        st.plotly_chart(vote_chart, use_container_width=True)

    probability_figure = charts.probability_figure(details.get("window_probs"))
    st.markdown("#### Per-window task-load probability")
    if probability_figure is None:
        st.info("window_probs: not provided by backend or not a valid probability series.")
    else:
        st.plotly_chart(probability_figure, use_container_width=True)

    quantum_figure = charts.quantum_figure(
        details.get("window_z0"), details.get("window_z1")
    )
    st.markdown("#### VQC <Z0>/<Z1> values")
    if quantum_figure is None:
        st.info("window_z0 / window_z1: not provided by backend or not aligned.")
    else:
        st.plotly_chart(quantum_figure, use_container_width=True)
        st.caption("Rest/task reference clusters: not provided by backend.")

    st.markdown("#### Optional explainability and baseline fields")
    waveform = details.get("eeg_waveform")
    if waveform is None:
        st.caption("eeg_waveform: not provided by backend.")
    else:
        try:
            waveform_chart = charts.waveform_figure(waveform)
        except ValueError as exc:
            st.warning("eeg_waveform was returned but is invalid.")
            st.text(str(exc))
        else:
            st.plotly_chart(waveform_chart, use_container_width=True)

    topomaps = details.get("topomaps")
    if topomaps is None:
        st.caption("topomaps: not provided by backend.")
    else:
        topomap_charts = charts.topomap_figures(topomaps)
        if not topomap_charts:
            st.warning("topomaps were returned but contain no supported numeric grids.")
        for band in ("theta", "alpha", "beta"):
            if not isinstance(topomaps, Mapping) or band not in topomaps:
                st.caption(f"topomaps.{band}: not provided by backend.")
            elif band not in topomap_charts:
                st.warning(f"topomaps.{band} was returned in an unsupported format.")
        for band, figure in topomap_charts.items():
            st.plotly_chart(figure, use_container_width=True, key=f"topomap_{band}")

    band_power = details.get("band_power")
    if band_power is None:
        st.caption("band_power: not provided by backend.")
    else:
        band_power_chart = charts.band_power_figure(band_power)
        if band_power_chart is None:
            st.warning("band_power was returned but has an unsupported structure.")
        else:
            st.plotly_chart(band_power_chart, use_container_width=True)

    baseline = details.get("baseline")
    if baseline is None:
        st.caption("baseline: not provided by backend.")
    elif isinstance(baseline, Mapping):
        if not baseline:
            st.caption("baseline fields: not provided by backend.")
        for field in ("model", "label", "score"):
            if field in baseline:
                st.text(f"Baseline {field}: {baseline[field]}")
            else:
                st.caption(f"baseline.{field}: not provided by backend.")
    else:
        st.warning("baseline was returned but is not a JSON object.")

    for field in ("n_windows", "runtime_s", "model_id", "hashes"):
        if field in details:
            st.text(f"{field}: {details[field]}")
        else:
            st.caption(f"{field}: not provided by backend.")

    warnings = details.get("warnings")
    if isinstance(warnings, list) and warnings:
        st.markdown("#### Backend warnings")
        for warning in warnings:
            st.text(f"Backend warning: {warning}")
    elif warnings is None:
        st.caption("warnings: not provided by backend.")


def _poll_fragment_body(job_id: str, recording_id: str) -> None:
    client = _client()
    try:
        job = _save_job_and_fetch_result(client, job_id, recording_id)
    except DemoApiError as exc:
        st.error("Could not poll the backend job.")
        st.text(str(exc))
        return
    finally:
        client.close()

    _render_job(job)
    status = str(job.get("status", "unknown")).strip().lower()
    if status in FINISHED_STATUSES | FAILED_STATUSES:
        st.rerun()


_fragment = getattr(st, "fragment", None)
if callable(_fragment):
    _fragment_poll: Any = _fragment(run_every=f"{POLL_INTERVAL_SECONDS}s")(
        _poll_fragment_body
    )
else:
    _fragment_poll = None


def _bounded_poll_fallback(job_id: str, recording_id: str) -> None:
    status_placeholder = st.empty()
    progress_placeholder = st.empty()
    client = _client()
    terminal = False
    try:
        for _ in range(FALLBACK_MAX_POLLS):
            try:
                job = _save_job_and_fetch_result(client, job_id, recording_id)
            except DemoApiError as exc:
                status_placeholder.error("Could not poll the backend job.")
                status_placeholder.text(str(exc))
                return

            status = str(job.get("status", "unknown")).strip().lower()
            status_placeholder.text(f"Job status: {status or 'unknown'}")
            stage = job.get("stage")
            if stage is not None:
                status_placeholder.text(f"Current stage: {stage}")
            progress = job.get("progress")
            if (
                isinstance(progress, (int, float))
                and not isinstance(progress, bool)
                and math.isfinite(float(progress))
                and 0 <= float(progress) <= 1
            ):
                progress_placeholder.progress(
                    float(progress), text=f"Backend progress: {progress:.0%}"
                )
            if status in FINISHED_STATUSES | FAILED_STATUSES:
                _render_job(job)
                terminal = True
                break
            time.sleep(POLL_INTERVAL_SECONDS)
    finally:
        client.close()

    if not terminal:
        st.warning(
            "The job is still running. This compatibility fallback polled "
            f"{FALLBACK_MAX_POLLS} times; revisit Analyze to continue."
        )


def _render_backend_health() -> None:
    client = _client()
    try:
        client.health()
    except DemoApiError as exc:
        st.error("Backend unavailable.")
        st.text(str(exc))
    else:
        st.success("Backend is available.")
    finally:
        client.close()


def render() -> None:
    st.markdown(
        """
        <style>
        :root {
            --eeg-surface: #18233B;
            --eeg-raised: #253452;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.title("Analyze recording")
    st.caption("Result label: rest vs task load (workload proxy).")

    try:
        upload_limit_mb = parse_upload_limit_mb(
            os.environ.get("EEG_DEMO_MAX_UPLOAD_MB")
        )
    except ValueError as exc:
        st.error(str(exc))
        return

    dataset = st.selectbox(
        "Dataset",
        ("STEW", "EEGMAT"),
        index=0,
        key="eeg_demo_dataset_selector",
        on_change=_clear_selected_recording,
    )
    allowed_extensions = ["txt"] if dataset == "STEW" else ["edf"]
    uploaded_file = st.file_uploader(
        "EEG recording",
        type=allowed_extensions,
        key="eeg_demo_upload",
        on_change=_clear_selected_recording,
        help=(
            "STEW accepts Emotiv text recordings. EEGMAT accepts EDF. "
            "The backend remains responsible for complete signal validation."
        ),
    )

    if uploaded_file is None:
        st.info("Select a recording to begin. No prediction is displayed until the backend returns one.")
    else:
        size_mb = uploaded_file.size / (1024 * 1024)
        exceeds_limit = upload_exceeds_limit(uploaded_file.size, upload_limit_mb)
        st.text(f"Selected: {uploaded_file.name} ({size_mb:.2f} MiB)")
        if exceeds_limit:
            st.error(
                f"File exceeds the {upload_limit_mb} MiB frontend upload limit."
            )
        if st.button(
            "Upload and analyze",
            type="primary",
            disabled=exceeds_limit,
        ):
            client = _client()
            try:
                created = client.create_recording(
                    uploaded_file.name,
                    uploaded_file.getvalue(),
                    dataset,
                    uploaded_file.type or "application/octet-stream",
                )
                recording_id = validate_api_path_id(
                    created.get("recording_id"), "recording_id"
                )
                job_id = validate_api_path_id(created.get("job_id"), "job_id")
            except (DemoApiError, ValueError) as exc:
                st.error("Upload failed.")
                st.text(str(exc))
            else:
                clear_active_recording(st.session_state)
                st.session_state.pop("eeg_demo_result_recording_id", None)
                st.session_state["eeg_demo_recording_id"] = recording_id
                st.session_state["eeg_demo_job_id"] = job_id
                st.session_state["eeg_demo_filename"] = uploaded_file.name
                st.session_state["eeg_demo_dataset"] = dataset
                st.success("Recording accepted by the backend.")
            finally:
                client.close()

    recording_id = st.session_state.get("eeg_demo_recording_id")
    job_id = st.session_state.get("eeg_demo_job_id")
    if not recording_id or not job_id:
        _render_backend_health()
        return

    st.text(f"Recording: {st.session_state.get('eeg_demo_filename', 'not provided')}")
    st.text(f"Dataset: {st.session_state.get('eeg_demo_dataset', 'not provided')}")
    job = st.session_state.get("eeg_demo_job")
    status = (
        str(job.get("status", "unknown")).strip().lower()
        if isinstance(job, Mapping)
        else ""
    )
    if status in FINISHED_STATUSES | FAILED_STATUSES:
        _render_job(job)
        result = (
            _load_result_for_recording(recording_id)
            if status in FINISHED_STATUSES
            else None
        )
        if isinstance(result, Mapping):
            _render_result(result)
        elif status in FINISHED_STATUSES:
            st.info("Prediction result: not provided by backend.")
    elif _fragment_poll is not None:
        _fragment_poll(job_id, recording_id)
    else:
        _bounded_poll_fallback(job_id, recording_id)
        job = st.session_state.get("eeg_demo_job")
        result = st.session_state.get("eeg_demo_result")
        if (
            isinstance(job, Mapping)
            and str(job.get("status", "unknown")).strip().lower()
            in FINISHED_STATUSES
            and isinstance(result, Mapping)
        ):
            _render_result(result)
