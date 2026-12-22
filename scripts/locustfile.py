"""Locust load test for POST /v1/score. Run it through scripts/load_test.py, which prepares the
leads and the API key, starts Locust with this file and writes reports/phase5/load_test.*

    uv run python scripts/load_test.py

This file imports nothing from the app and does no slow work while it loads. Locust runs on
gevent, whose event loop reads the clock once when it is created: slow work before the loop's
first pass makes the run-time limit fire early, and the test ends before its time.
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path

from locust import HttpUser, constant, task

try:
    API_KEY = os.environ["LOADTEST_API_KEY"]  # never printed
    LEADS: list[dict] = json.loads(
        Path(os.environ["LOADTEST_LEADS_FILE"]).read_text(encoding="utf-8")
    )
except KeyError as missing:
    raise RuntimeError(
        f"{missing} is not set. Run the load test with: uv run python scripts/load_test.py"
    ) from None


class CrmClient(HttpUser):
    """One CRM process scoring leads back to back (no think time)."""

    wait_time = constant(0)

    def on_start(self) -> None:
        self.client.headers["X-API-Key"] = API_KEY
        self.rng = random.Random()

    @task
    def score(self) -> None:
        with self.client.post(
            "/v1/score",
            json={"lead": self.rng.choice(LEADS)},
            name="POST /v1/score",
            catch_response=True,
        ) as response:
            if response.status_code != 200:
                response.failure(f"HTTP {response.status_code}")
            elif "probability" not in response.json():
                response.failure("No probability in the response")
