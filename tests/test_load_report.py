"""The load-test report reads Locust's CSV correctly, and the README quotes it."""

from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

from leadscore.readme import render_results

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "load_test.py"
spec = importlib.util.spec_from_file_location("load_test", SCRIPT)
load_test = importlib.util.module_from_spec(spec)
spec.loader.exec_module(load_test)

HEADER = [
    "Type", "Name", "Request Count", "Failure Count", "Median Response Time",
    "Average Response Time", "Min Response Time", "Max Response Time", "Average Content Size",
    "Requests/s", "Failures/s", "50%", "66%", "75%", "80%", "90%", "95%", "98%", "99%",
    "99.9%", "99.99%", "100%",
]  # fmt: skip


def write_locust_csv(path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(HEADER)
        writer.writerow(
            ["POST", "POST /v1/score", 12000, 3, 21, 24.6, 5, 410, 900, 199.8, 0.05,
             21, 24, 27, 29, 35, 44, 60, 75, 160, 400, 410]
        )  # fmt: skip
        writer.writerow(
            ["", "Aggregated", 12000, 3, 21, 24.6, 5, 410, 900, 199.8, 0.05,
             21, 24, 27, 29, 35, 44, 60, 75, 160, 400, 410]
        )  # fmt: skip


def test_locust_statistics_are_read_from_the_score_row(tmp_path):
    write_locust_csv(tmp_path / "locust_stats.csv")
    stats = load_test.read_stats(tmp_path / "locust_stats.csv")
    assert stats["requests"] == 12000
    assert stats["failures"] == 3
    assert stats["failure_rate"] == 0.0003
    assert (stats["p50_ms"], stats["p95_ms"], stats["p99_ms"]) == (21.0, 44.0, 75.0)
    assert stats["requests_per_second"] == 199.8
    # Locust's rate is requests over the time requests flowed: 12,000 / 199.8 per second.
    assert stats["seconds_with_requests"] == 60.1


def test_report_and_readme_quote_the_same_numbers(tmp_path):
    write_locust_csv(tmp_path / "locust_stats.csv")
    payload = {
        "generated_at": "2026-12-16T12:00:00+00:00",
        "endpoint": "POST /v1/score",
        "host": "http://localhost:8000",
        "users": 20,
        "spawn_rate": 10,
        "duration_seconds": 60,
        "tenant": "client-a",
        "leads_available": 4415,
        "api_workers": 2,
        "results": load_test.read_stats(tmp_path / "locust_stats.csv"),
        "machine": {"cpu": "Test CPU", "logical_cpus": 8, "memory_gb": 16.0, "os": "TestOS"},
    }
    load_test.write_markdown(payload, tmp_path / "load_test.md")
    report = (tmp_path / "load_test.md").read_text(encoding="utf-8")
    assert "| 12,000 | 3 | 199.8 req/s | 21 ms | 44 ms | 75 ms | 410 ms | 60.1 s |" in report
    assert "one of client-a's own leads" in report
    assert "4,415 leads to pick from" in report
    assert "Test CPU" in report

    reports = tmp_path / "reports"
    (reports / "phase5").mkdir(parents=True)
    (reports / "phase5" / "load_test.json").write_text(json.dumps(payload), encoding="utf-8")
    block = render_results(reports)
    assert "p95 44 ms" in block
    assert "199.8 requests/s" in block
    assert "reports/phase5/load_test.json" in block


def test_no_reports_means_no_numbers(tmp_path):
    assert render_results(tmp_path) == "No reports have been generated yet."
