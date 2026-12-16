# Frontend redesign spec (demo/ui only)

Goal: replace the generic dashboard with a premium scientific-research site.
Dark navy base, tasteful violet accent, excellent typography. Streamlit stays
the framework.

## Hard rules
1. Edit only files under demo/ui/. If anything else seems essential, STOP and
   explain why before touching it.
2. Never modify: inference code, demo/inference, demo/release, checkpoints,
   data/, preprocessing/, models/, research logs/*.md, requirements files.
3. Do not edit demo/ui/api_client.py or demo/ui/safety.py (additive helpers go
   in new modules). Existing tests test_api_client.py and test_safety.py must
   keep passing unchanged.
4. Preserve the API contract in DEMO_SPEC.md section 5 and the README:
   GET /api/health, /api/models, /api/recordings, /api/jobs/{id},
   /api/recordings/{id}/result; POST /api/recordings with multipart fields
   `file` and `dataset`. Job fields: status, stage, progress (0-1), error.
5. Never invent metrics, predictions, probabilities, waveforms or claims. If
   the backend does not return a field, show an explicit "not provided by
   backend" state. No placeholder or synthetic data anywhere. No fixture/demo
   mode.
6. Every number or scientific claim shown on a static page lives in
   content.py with a `source` string (file name, and seed/split where
   relevant). Results numbers may only be transcribed from the repo's own
   docs (EXPERIMENTAL_VALIDATION.md, EXPERIMENT_LOG.md, CHANGELOG.md,
   eval_manifest.txt, saved CSV/JSON results). If a value or CI is not in a
   file, leave it out and list it in your report. Do not estimate.
7. No new dependencies beyond requirements-demo.txt (streamlit, plotly,
   httpx...). No .streamlit/config.toml. No external JS libraries. Fonts via
   CSS with full fallback stacks so it works offline.
8. Do not deploy anything. Do not bypass Windows Application Control; if a
   DLL is blocked, stop and report.
9. Wording: output is "rest vs task load (workload proxy)", never a clinical
   or diagnostic claim. Masthead may use the project name "EEG Stress
   Detection using Hybrid Quantum Machine Learning". Footer disclaimer on
   every page.

## Design tokens
- bg #070B18; surface #0D1426; surface-raised #131B35; border rgba(163,174,200,.14)
- text #E6EAF5; muted #A3AEC8 (keep WCAG AA contrast)
- accent violet #8B7CF6 (dark variant #6D5BEA); "rest" = steel blue-grey
  #7C8AA5; "task load" = violet
- Type: serif display for headlines, clean sans for body, mono for numbers and
  hashes. Reading column ~72ch. Hairline borders, generous spacing.
- Responsive: CSS grid, clamp() type, breakpoints ~900px and ~600px. Plotly
  charts full width, same dark theme.
- The sidebar is hidden; navigation is a top bar.

## Structure
demo/ui/
  app.py            entry only: page config, theme, st.navigation, footer
  theme.py          CSS tokens + injection
  content.py        all static facts, each with a `source`
  results.py        parsing helpers moved from the old app.py (same behaviour)
  charts.py         plotly figures (window probs, Z0/Z1, vote bar, waveform,
                    CV results)
  components/pipeline.html   self-contained interactive SVG/HTML/JS diagram
  views/            (NOT pages/, which triggers Streamlit legacy routing)
    overview.py methodology.py datasets.py architecture.py results.py
    explainability.py limitations.py analyze.py history.py model_card.py
Entry command must remain: streamlit run demo\ui\app.py

## Pages
- Overview: research problem, approach in one paragraph, what this is / is not.
- Methodology: preprocessing chain, subject-level splits, train-only
  statistics, nested subject-wise CV, label-shuffle controls (only what the
  logs document).
- Datasets: EEGMAT vs STEW side by side (channels, sampling rate, subjects,
  labels, epoching, SWT level). Facts from logs only.
- Architecture: interactive pipeline (below).
- Results: nested-CV tables/charts with CIs where documented, Welch baselines
  beside deep models, the pooled VQC-vs-MLP null result, a note that rankings
  flip across datasets, seed noted. Single-split numbers are secondary and
  caveated if shown at all.
- Explainability: <Z0>/<Z1> cluster separation, Subject14 case study,
  near-uniform attention weights stated as a limitation. Text/figures only
  from documented outputs.
- Limitations: small N, rest always recorded before task (condition confounded
  with recording order), simulated 2-qubit circuit, no clinical validity,
  single-seed CV, EEGMAT backend support not verified.
- Analyze: dataset select (STEW default; EEGMAT labelled as not yet verified
  in backend), upload with the existing safety.py limits, automatic job
  polling with st.fragment(run_every=...) (no manual refresh buttons), result
  auto-loads when status is finished. Result view: verdict, vote bar,
  window-probability timeline, Z0/Z1 scatter, optional waveform, optional
  topomaps/band power/baseline ONLY if present in the result JSON.
  Backend down: clear status banner, no result.
- History, Model card: same endpoints as today, restyled; model card renders
  /api/models.

## Interactive pipeline (components/pipeline.html)
Embedded with st.components.v1.html. Flow: Raw EEG -> Filter -> SWT denoise ->
FASLT -> ConvMixer (64-d) in parallel with Azimuthal topomap (theta/alpha/
beta) -> EfficientNet-B0 (1280-d); Fusion -> Reduction -> 10-epoch windows,
stride 5 -> Bi-LSTM + additive attention (128-d pooled) -> 2-qubit VQC
(<Z0>,<Z1>) -> window probability -> majority vote (ties to rest).
Click a node -> detail panel (shapes/params). STEW/EEGMAT toggle for the
dataset-specific values (channels 14 vs 19, SWT level 3 vs 4, sampling rate
128 vs 500 Hz). Verify every parameter against the code/logs before writing it;
omit anything you cannot verify. Vertical layout on narrow widths. Keyboard
accessible nodes.

## Testing
Unit tests (unittest, like the existing ones) for results.py helpers and for
content.py (every entry has a non-empty source). Existing tests must pass.
Never ship fake data to make a page look populated.