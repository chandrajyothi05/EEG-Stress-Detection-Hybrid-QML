# Frontend-only dashboard

This Streamlit app is a separate frontend. It calls the documented FastAPI
routes only; it does not load checkpoints, inspect uploaded EEG locally, run
inference, or generate placeholder predictions.

## Run

From the repository root, using the demo environment:

```powershell
py -3.13 -m venv "$env:USERPROFILE\eeg-demo-venv"
& "$env:USERPROFILE\eeg-demo-venv\Scripts\Activate.ps1"
python -m pip install -r demo\requirements-demo.txt
$env:EEG_DEMO_API_URL = "http://127.0.0.1:8000"
streamlit run demo\ui\app.py
```

The API is not implemented by this frontend task. Until a compatible backend
is running, the dashboard reports connection errors and has no prediction
results. The API base URL can be changed with `EEG_DEMO_API_URL`.

The History view requests saved recording metadata from `GET /api/recordings`.
The Model card view requests model metadata from `GET /api/models` and also
shows source-tagged research context. Both requests are made only when their
refresh button is selected. The shared footer disclaimer appears across the
dashboard pages.

The frontend expects the routes in `DEMO_SPEC.md`: health, model metadata,
recording upload, job status, history, and recording result. For upload, the
multipart fields are `file` and `dataset`; the response needs string-valued
`recording_id` and `job_id`. The job response uses `status`, `stage`,
`progress` (0 to 1), and optional `error`. Result fields follow the result JSON
contract in the spec.

The browser-side upload limit defaults to 50 MiB and can be changed with
`EEG_DEMO_MAX_UPLOAD_MB` (accepted range: 1 to 512). The backend must enforce
its own independent limit and validate file type, channels, sampling rate, and
duration. Optional waveform plots are limited to 20,000 samples and 32
channels.

The current result contract contains per-window scores but does not contain
waveform samples. The UI therefore does not draw an EEG waveform unless a
backend provides the optional `eeg_waveform` result field with numeric
`time_s` and a `channels` mapping from channel names to aligned sample arrays.
The backend must validate and bound this payload; no synthetic signal is used.

STEW is the dataset in the current frozen inference wrapper. The EEGMAT option
is present for the documented future API contract but is not evidence that
the current backend supports EEGMAT.
