"""The batch benchmark (Phase 3 report): a repeated job adds no predictions, and in queue mode
the benchmark waits for the worker to really run the job again."""

from __future__ import annotations

import json
import threading
import time

from leadscore import demos
from leadscore.batch import run_batch_job


def test_benchmark_reports_no_duplicates_for_the_repeated_job(env):
    payload = demos.benchmark_batch(env.settings, env.factory, env.scoring, n=250)

    first, second = payload["runs"]
    assert first["status"] == second["status"] == "succeeded"
    assert (first["job_runs"], second["job_runs"]) == (1, 2)
    assert first["predictions_after_run"] == second["predictions_after_run"] == 250
    assert payload["duplicates_created_by_repeat"] == 0
    saved = env.settings.reports_dir / "phase3" / "batch_benchmark.json"
    assert json.loads(saved.read_text(encoding="utf-8"))["leads"] == 250
    assert (env.settings.reports_dir / "phase3" / "batch_benchmark.md").exists()


def test_benchmark_via_queue_waits_for_the_repeated_run(env, monkeypatch):
    """A queued job is picked up a moment later. Until then a repeated job still shows its
    previous run's "succeeded", so stopping at the first status check measured nothing."""
    delay = 0.6

    class SlowWorker:
        def __init__(self, redis_url: str, queue_name: str) -> None:
            pass

        def submit(self, job_id: int) -> None:
            def work() -> None:
                time.sleep(delay)
                run_batch_job(job_id, env.factory, env.scoring, env.settings)

            threading.Thread(target=work, daemon=True).start()

    monkeypatch.setattr("leadscore.worker.queue.RQBatchRunner", SlowWorker)
    payload = demos.benchmark_batch(env.settings, env.factory, env.scoring, n=250, via_queue=True)

    first, second = payload["runs"]
    assert (first["job_runs"], second["job_runs"]) == (1, 2)
    assert second["wall_seconds"] >= delay
    assert payload["duplicates_created_by_repeat"] == 0
