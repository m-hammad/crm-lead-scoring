"""Initial schema: tenants, leads, predictions, batch jobs, promotions, drift runs, alerts.

Revision ID: 0001
Revises:
Create Date: 2026-12-16
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0001"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def json_type() -> sa.types.TypeEngine:
    # JSONB on PostgreSQL, JSON elsewhere (SQLite in tests).
    return sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql")


def timestamp(name: str, nullable: bool = False) -> sa.Column:
    return sa.Column(name, sa.DateTime(timezone=True), nullable=nullable)


def upgrade() -> None:
    op.create_table(
        "tenants",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("slug", sa.String(64), nullable=False, unique=True),
        sa.Column("name", sa.String(200), nullable=False),
        sa.Column("api_key_hash", sa.String(64), nullable=False, unique=True),
        sa.Column("model_scope", sa.String(64), nullable=False),
        sa.Column("model_decision", json_type(), nullable=True),
        sa.Column("data_source", sa.String(32), nullable=True),
        timestamp("created_at"),
    )

    op.create_table(
        "leads",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column(
            "tenant_id",
            sa.Integer(),
            sa.ForeignKey("tenants.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("external_id", sa.String(100), nullable=False),
        sa.Column("display_name", sa.String(200), nullable=True),
        sa.Column("attributes", json_type(), nullable=False),
        sa.Column("converted", sa.Integer(), nullable=True),
        timestamp("outcome_at", nullable=True),
        sa.Column("latest_score", sa.Float(), nullable=True),
        sa.Column("latest_band", sa.String(8), nullable=True),
        sa.Column("latest_model", sa.String(100), nullable=True),
        timestamp("scored_at", nullable=True),
        timestamp("created_at"),
        timestamp("updated_at"),
        sa.UniqueConstraint("tenant_id", "external_id", name="uq_leads_tenant_external_id"),
    )
    op.create_index("ix_leads_tenant_id", "leads", ["tenant_id"])
    op.create_index("ix_leads_tenant_latest_score", "leads", ["tenant_id", "latest_score"])

    op.create_table(
        "batch_jobs",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column(
            "tenant_id",
            sa.Integer(),
            sa.ForeignKey("tenants.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("status", sa.String(32), nullable=False),
        sa.Column("total", sa.Integer(), nullable=False),
        sa.Column("processed", sa.Integer(), nullable=False),
        sa.Column("failed_leads", sa.Integer(), nullable=False),
        sa.Column("chunks_total", sa.Integer(), nullable=False),
        sa.Column("chunks_done", sa.Integer(), nullable=False),
        sa.Column("chunks_failed", sa.Integer(), nullable=False),
        sa.Column("retries", sa.Integer(), nullable=False),
        sa.Column("runs", sa.Integer(), nullable=False),
        sa.Column("model_scope", sa.String(64), nullable=True),
        sa.Column("model_version", sa.String(32), nullable=True),
        sa.Column("error", sa.Text(), nullable=True),
        timestamp("created_at"),
        timestamp("started_at", nullable=True),
        timestamp("finished_at", nullable=True),
    )
    op.create_index("ix_batch_jobs_tenant_id", "batch_jobs", ["tenant_id"])

    op.create_table(
        "predictions",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column(
            "tenant_id",
            sa.Integer(),
            sa.ForeignKey("tenants.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "lead_id", sa.Integer(), sa.ForeignKey("leads.id", ondelete="CASCADE"), nullable=True
        ),
        sa.Column(
            "batch_job_id",
            sa.Integer(),
            sa.ForeignKey("batch_jobs.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column("model_scope", sa.String(64), nullable=False),
        sa.Column("model_version", sa.String(32), nullable=False),
        sa.Column("input_hash", sa.String(64), nullable=False),
        sa.Column("features", json_type(), nullable=False),
        sa.Column("probability", sa.Float(), nullable=False),
        sa.Column("band", sa.String(8), nullable=False),
        sa.Column("reasons", json_type(), nullable=False),
        sa.Column("latency_ms", sa.Float(), nullable=True),
        timestamp("created_at"),
        # Idempotency: one row per (lead, model, input), so repeated batch jobs add nothing.
        sa.UniqueConstraint(
            "lead_id",
            "model_scope",
            "model_version",
            "input_hash",
            name="uq_predictions_lead_model_input",
        ),
    )
    op.create_index("ix_predictions_lead_id", "predictions", ["lead_id"])
    op.create_index("ix_predictions_tenant_created", "predictions", ["tenant_id", "created_at"])

    op.create_table(
        "promotions",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("scope", sa.String(64), nullable=False),
        sa.Column("action", sa.String(16), nullable=False),
        sa.Column("accepted", sa.Boolean(), nullable=False),
        sa.Column("challenger_version", sa.String(32), nullable=True),
        sa.Column("champion_before", sa.String(32), nullable=True),
        sa.Column("champion_after", sa.String(32), nullable=True),
        sa.Column("reasons", json_type(), nullable=False),
        sa.Column("metrics", json_type(), nullable=True),
        sa.Column("note", sa.Text(), nullable=True),
        timestamp("created_at"),
    )
    op.create_index("ix_promotions_scope", "promotions", ["scope"])

    op.create_table(
        "drift_runs",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column(
            "tenant_id",
            sa.Integer(),
            sa.ForeignKey("tenants.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("model_scope", sa.String(64), nullable=False),
        sa.Column("model_version", sa.String(32), nullable=False),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("n_reference", sa.Integer(), nullable=False),
        sa.Column("n_current", sa.Integer(), nullable=False),
        sa.Column("drift_share", sa.Float(), nullable=True),
        sa.Column("drifted_columns", json_type(), nullable=False),
        sa.Column("report_path", sa.String(300), nullable=True),
        sa.Column("summary", json_type(), nullable=True),
        timestamp("window_start", nullable=True),
        timestamp("created_at"),
    )
    op.create_index("ix_drift_runs_tenant_id", "drift_runs", ["tenant_id"])

    op.create_table(
        "alerts",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column(
            "tenant_id",
            sa.Integer(),
            sa.ForeignKey("tenants.id", ondelete="CASCADE"),
            nullable=True,
        ),
        sa.Column("kind", sa.String(32), nullable=False),
        sa.Column("severity", sa.String(16), nullable=False),
        sa.Column("message", sa.Text(), nullable=False),
        sa.Column("details", json_type(), nullable=True),
        sa.Column(
            "drift_run_id",
            sa.Integer(),
            sa.ForeignKey("drift_runs.id", ondelete="SET NULL"),
            nullable=True,
        ),
        timestamp("created_at"),
    )
    op.create_index("ix_alerts_tenant_id", "alerts", ["tenant_id"])


def downgrade() -> None:
    for table in (
        "alerts",
        "drift_runs",
        "promotions",
        "predictions",
        "batch_jobs",
        "leads",
        "tenants",
    ):
        op.drop_table(table)
