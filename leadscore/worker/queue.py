"""Queue batch jobs on Redis for the RQ worker."""

from __future__ import annotations

from redis import Redis
from rq import Queue

from leadscore.batch import BatchRunner


class RQBatchRunner(BatchRunner):
    def __init__(self, redis_url: str, queue_name: str):
        self.redis_url = redis_url
        self.queue_name = queue_name

    def submit(self, job_id: int) -> None:
        queue = Queue(self.queue_name, connection=Redis.from_url(self.redis_url))
        # The RQ job ID is derived from ours, so a job is easy to find in Redis. Running the same
        # job twice is harmless anyway: predictions are idempotent (see leadscore/batch.py).
        queue.enqueue(
            "leadscore.worker.jobs.run_batch_job",
            job_id,
            job_id=f"batch-{job_id}",
            job_timeout=3600,
            result_ttl=86400,
            failure_ttl=7 * 86400,
        )
