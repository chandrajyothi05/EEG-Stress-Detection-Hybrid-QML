"""HTTP client for the documented demo API; contains no inference logic."""

from __future__ import annotations

from typing import Any

import httpx

from demo.ui.safety import validate_api_path_id


class DemoApiError(RuntimeError):
    """A backend request failed or returned an invalid response."""


class DemoApiClient:
    def __init__(
        self,
        base_url: str,
        timeout_s: float = 8.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        normalized_url = base_url.strip().rstrip("/")
        if not normalized_url:
            raise ValueError("API base URL must not be empty")
        self._client = httpx.Client(
            base_url=normalized_url,
            timeout=timeout_s,
            transport=transport,
        )

    def close(self) -> None:
        self._client.close()

    def _request_json(
        self,
        method: str,
        path: str,
        **kwargs: Any,
    ) -> Any:
        try:
            response = self._client.request(method, path, **kwargs)
            response.raise_for_status()
            return response.json()
        except httpx.HTTPStatusError as exc:
            detail = exc.response.text[:500]
            raise DemoApiError(
                f"Backend returned HTTP {exc.response.status_code} for "
                f"{path}: {detail}"
            ) from exc
        except httpx.RequestError as exc:
            raise DemoApiError(
                f"Could not reach demo API at {self._client.base_url}: {exc}"
            ) from exc
        except ValueError as exc:
            raise DemoApiError(
                f"Backend returned invalid JSON for {path}"
            ) from exc

    def health(self) -> dict[str, Any]:
        return self._expect_dict(self._request_json("GET", "/api/health"), "/api/health")

    def models(self) -> Any:
        return self._request_json("GET", "/api/models")

    def create_recording(
        self,
        filename: str,
        content: bytes,
        dataset: str,
        content_type: str,
    ) -> dict[str, Any]:
        response = self._request_json(
            "POST",
            "/api/recordings",
            data={"dataset": dataset},
            files={"file": (filename, content, content_type)},
        )
        return self._expect_dict(response, "/api/recordings")

    def job(self, job_id: str) -> dict[str, Any]:
        try:
            safe_job_id = validate_api_path_id(job_id, "job_id")
        except ValueError as exc:
            raise DemoApiError(str(exc)) from exc
        response = self._request_json("GET", f"/api/jobs/{safe_job_id}")
        return self._expect_dict(response, f"/api/jobs/{job_id}")

    def recordings(self) -> Any:
        return self._request_json("GET", "/api/recordings")

    def result(self, recording_id: str) -> dict[str, Any]:
        try:
            safe_recording_id = validate_api_path_id(recording_id, "recording_id")
        except ValueError as exc:
            raise DemoApiError(str(exc)) from exc
        response = self._request_json(
            "GET", f"/api/recordings/{safe_recording_id}/result"
        )
        return self._expect_dict(
            response, f"/api/recordings/{recording_id}/result"
        )

    @staticmethod
    def _expect_dict(value: Any, endpoint: str) -> dict[str, Any]:
        if not isinstance(value, dict):
            raise DemoApiError(f"Backend response for {endpoint} must be a JSON object")
        return value
