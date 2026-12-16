"""Focused tests for the frontend's HTTP-only API adapter."""

from __future__ import annotations

import json
import unittest

import httpx

from demo.ui.api_client import DemoApiClient, DemoApiError


class DemoApiClientTests(unittest.TestCase):
    def test_upload_sends_documented_file_and_dataset_fields(self) -> None:
        requests: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return httpx.Response(
                200,
                json={"recording_id": "rec-1", "job_id": "job-1"},
            )

        client = DemoApiClient(
            "http://demo.test", transport=httpx.MockTransport(handler)
        )
        try:
            response = client.create_recording(
                "sample.txt",
                b"recording bytes",
                "STEW",
                "text/plain",
            )
        finally:
            client.close()

        self.assertEqual(response, {"recording_id": "rec-1", "job_id": "job-1"})
        self.assertEqual(requests[0].method, "POST")
        self.assertEqual(requests[0].url.path, "/api/recordings")
        body = requests[0].read().decode("utf-8")
        self.assertIn('name="dataset"', body)
        self.assertIn("STEW", body)
        self.assertIn('name="file"; filename="sample.txt"', body)
        self.assertIn("recording bytes", body)

    def test_backend_http_error_is_reported(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(422, text="unsupported channels")

        client = DemoApiClient(
            "http://demo.test", transport=httpx.MockTransport(handler)
        )
        try:
            with self.assertRaisesRegex(DemoApiError, "HTTP 422.*unsupported channels"):
                client.health()
        finally:
            client.close()

    def test_non_object_job_response_is_rejected(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, content=json.dumps(["invalid"]).encode())

        client = DemoApiClient(
            "http://demo.test", transport=httpx.MockTransport(handler)
        )
        try:
            with self.assertRaisesRegex(DemoApiError, "must be a JSON object"):
                client.job("job-1")
        finally:
            client.close()

    def test_job_and_recording_ids_must_be_safe_path_segments(self) -> None:
        requests: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return httpx.Response(200, json={})

        client = DemoApiClient(
            "http://demo.test", transport=httpx.MockTransport(handler)
        )
        try:
            with self.assertRaisesRegex(DemoApiError, "job_id"):
                client.job("../recordings")
            with self.assertRaisesRegex(DemoApiError, "recording_id"):
                client.result("id?next=/api/health")
            self.assertEqual(requests, [])

            client.job("job_abc-123")
            client.result("recording_abc-123")
        finally:
            client.close()
        self.assertEqual(
            [request.url.path for request in requests],
            [
                "/api/jobs/job_abc-123",
                "/api/recordings/recording_abc-123/result",
            ],
        )


if __name__ == "__main__":
    unittest.main()
