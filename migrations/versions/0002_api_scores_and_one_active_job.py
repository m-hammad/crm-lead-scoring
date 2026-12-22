"""Record every score made through the API; allow one active batch job per tenant.

- predictions: the unique key on (lead, model scope, model version, input hash) now covers only
  rows written by batch jobs (a partial unique index). Rerunning a job still inserts nothing new,
  and every score made through the API is recorded, even an exact repeat.
- batch_jobs: a partial unique index allows at most one queued or running job per tenant, so two
  "Rescore all leads" requests can't both start a job. If a tenant already has several active
  jobs (left behind by a crashed worker), all but the newest are marked failed first; otherwise
  the index couldn't be created.

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-19
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0002"
down_revision: str | None = "0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

# The same conditions as in leadscore/db/models.py.
BATCH_ROWS = "batch_job_id IS NOT NULL"
ACTIVE_JOBS = "status IN ('queued', 'running')"
PREDICTION_KEY = ["lead_id", "model_scope", "model_version", "input_hash"]


def upgrade() -> None:
    # SQLite can't drop a constraint in place; batch mode rebuilds the table there.
    with op.batch_alter_table("predictions") as batch:
        batch.drop_constraint("uq_predictions_lead_model_input", type_="unique")
    op.create_index(
        "uq_predictions_batch_lead_model_input",
        "predictions",
        PREDICTION_KEY,
        unique=True,
        postgresql_where=sa.text(BATCH_ROWS),
        sqlite_where=sa.text(BATCH_ROWS),
    )

    op.execute(
        "UPDATE batch_jobs SET status = 'failed', "
        "error = 'Marked failed by migration 0002: a newer job for the same company was active.' "
        f"WHERE {ACTIVE_JOBS} AND id NOT IN "
        f"(SELECT max(id) FROM batch_jobs WHERE {ACTIVE_JOBS} GROUP BY tenant_id)"
    )
    op.create_index(
        "uq_batch_jobs_one_active_per_tenant",
        "batch_jobs",
        ["tenant_id"],
        unique=True,
        postgresql_where=sa.text(ACTIVE_JOBS),
        sqlite_where=sa.text(ACTIVE_JOBS),
    )


def downgrade() -> None:
    op.drop_index("uq_batch_jobs_one_active_per_tenant", table_name="batch_jobs")
    op.drop_index("uq_predictions_batch_lead_model_input", table_name="predictions")
    # The old key covers every row, so repeated scores of a stored lead must go first: keep the
    # earliest of each. One-off scores (no stored lead) never conflicted and are all kept.
    columns = ", ".join(PREDICTION_KEY)
    op.execute(
        "DELETE FROM predictions WHERE lead_id IS NOT NULL AND id NOT IN "
        f"(SELECT min(id) FROM predictions WHERE lead_id IS NOT NULL GROUP BY {columns})"
    )
    with op.batch_alter_table("predictions") as batch:
        batch.create_unique_constraint("uq_predictions_lead_model_input", PREDICTION_KEY)
