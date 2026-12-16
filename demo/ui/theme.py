"""Shared dark research-dashboard theme and page chrome."""

from __future__ import annotations

import streamlit as st


def inject_theme() -> None:
    st.markdown(
        """
        <style>
        :root {
            color-scheme: dark;
            --eeg-bg: #070B18;
            --eeg-surface: #0D1426;
            --eeg-raised: #131B35;
            --eeg-border: rgba(163, 174, 200, .14);
            --eeg-text: #E6EAF5;
            --eeg-muted: #A3AEC8;
            --eeg-violet: #8B7CF6;
            --eeg-violet-dark: #6D5BEA;
        }
        .stApp {
            color: var(--eeg-text);
            background:
                radial-gradient(ellipse at 82% 0%, rgba(109, 91, 234, .12), transparent 34rem),
                var(--eeg-bg);
        }
        [data-testid="stHeader"] { background: rgba(7, 11, 24, .92); }
        [data-testid="stSidebar"] { display: none; }
        .block-container {
            max-width: 1440px;
            padding: clamp(1.2rem, 3vw, 2.8rem) clamp(1rem, 4vw, 3rem) 2rem;
        }
        h1, h2, h3 {
            color: var(--eeg-text);
            letter-spacing: -.025em;
        }
        h1 {
            font-family: Georgia, "Times New Roman", serif;
            font-size: clamp(2.2rem, 5vw, 4.2rem);
            line-height: 1.05;
        }
        p, label, .stMarkdown { color: var(--eeg-text); }
        .eeg-topbar {
            border-bottom: 1px solid var(--eeg-border);
            margin-bottom: 2rem;
            padding-bottom: .8rem;
        }
        .eeg-kicker {
            color: var(--eeg-violet);
            font-family: ui-monospace, "Cascadia Code", Consolas, monospace;
            font-size: .72rem;
            letter-spacing: .14em;
            text-transform: uppercase;
        }
        .eeg-panel {
            background: linear-gradient(145deg, var(--eeg-surface), var(--eeg-raised));
            border: 1px solid var(--eeg-border);
            border-radius: 16px;
            margin: 1.5rem 0;
            padding: clamp(1.1rem, 3vw, 2rem);
        }
        [role="radiogroup"] { gap: .35rem; }
        [role="radiogroup"] label {
            border: 1px solid transparent;
            border-radius: 999px;
            padding: .3rem .8rem;
        }
        [role="radiogroup"] label:has(input:checked) {
            background: rgba(139, 124, 246, .15);
            border-color: rgba(139, 124, 246, .38);
        }
        [data-testid="stMetric"] {
            background: var(--eeg-surface);
            border: 1px solid var(--eeg-border);
            border-radius: 14px;
            padding: 1rem;
        }
        div.stButton > button[kind="primary"] {
            background: var(--eeg-violet);
            border-color: var(--eeg-violet);
            color: var(--eeg-bg);
        }
        div.stButton > button[kind="primary"]:hover {
            background: #A99DFF;
            border-color: #A99DFF;
            color: var(--eeg-bg);
        }
        .eeg-footer {
            border-top: 1px solid var(--eeg-border);
            color: var(--eeg-muted);
            font-size: .84rem;
            margin-top: 3rem;
            padding: 1rem 0 .4rem;
        }
        .eeg-footer strong { color: var(--eeg-text); }
        @media (max-width: 900px) {
            .block-container { padding-top: 1.2rem; }
            [role="radiogroup"] { flex-wrap: wrap; }
        }
        @media (max-width: 600px) {
            .eeg-panel { border-radius: 12px; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_stub(title: str) -> None:
    st.markdown(
        '<div class="eeg-panel"><div class="eeg-kicker">'
        "RESEARCH DASHBOARD · PHASE A"
        "</div></div>",
        unsafe_allow_html=True,
    )
    st.title(title)
    st.info("This page is a styled shell; its content has not been migrated in Phase A.")


def render_footer() -> None:
    st.markdown(
        '<div class="eeg-footer"><strong>Research demonstration only.</strong> '
        "Output is rest vs task load (workload proxy); it is not a clinical "
        "diagnosis or validated stress assessment.</div>",
        unsafe_allow_html=True,
    )
