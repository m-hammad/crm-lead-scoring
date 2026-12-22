"""Batch jobs are handed to the RQ worker through Redis (an in-memory Redis here)."""

from __future__ import annotations

import fakeredis
from rq import Queue

from leadscore.worker import queue as queue_module
from leadscore.worker.queue import RQBatchRunner


def test_a_batch_job_is_queued_for_the_worker(monkeypatch):
    server = fakeredis.FakeServer()
    monkeypatch.setattr(
        queue_module.Redis, "from_url", lambda url: fakeredis.FakeRedis(server=server)
    )
    RQBatchRunner("redis://not-used", "leadscore").submit(7)

    queue = Queue("leadscore", connection=fakeredis.FakeRedis(server=server))
    assert queue.count == 1
    job = queue.fetch_job("batch-7")
    assert job.func_name == "leadscore.worker.jobs.run_batch_job"
    assert job.args == (7,)
    assert job.timeout == 3600
