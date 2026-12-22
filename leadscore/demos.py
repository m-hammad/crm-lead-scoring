"""Measured demos that write the reports for phases 3, 4 and 5."""

from __future__ import annotations

import logging
import secrets
import statistics
import time

import numpy as np
from sqlalchemy import delete, func, insert, select
from sqlalchemy.orm import Session, sessionmaker

from leadscore.batch import ACTIVE_STATUSES, create_job, run_batch_job
from leadscore.config import Settings
from leadscore.data.clean import clean_leads
from leadscore.data.split import split_frame
from leadscore.data.synthetic import generate_leads
from leadscore.db.models import Alert, BatchJob, DriftRun, Lead, Prediction, Tenant, utcnow
from leadscore.db.repo import hash_api_key, tenant_by_slug
from leadscore.db.session import session_scope
from leadscore.lifecycle import promote, promotion_dict, retrain, rollback
from leadscore.machine import machine_specs
from leadscore.monitoring.simulate import simulate_drift
from leadscore.registry.base import CHAMPION, GLOBAL_SCOPE, ModelStore
from leadscore.scoring import ScoringService, clean_attributes
from leadscore.training.reports import fmt, now_iso, pct, write_json
from leadscore.training.train import train_scope

log = logging.getLogger(__name__)
BENCHMARK_SLUG = "benchmark"
QUEUE_TIMEOUT_SECONDS = 600


# --- Phase 3: batch scoring benchmark --------------------------------------------------------
def _remove_benchmark_tenant(session: Session) -> None:
    tenant = tenant_by_slug(session, BENCHMARK_SLUG)
    if tenant is None:
        return
    for model in (Prediction, BatchJob, Alert, DriftRun, Lead):
        session.execute(delete(model).where(model.tenant_id == tenant.id))
    session.delete(tenant)
    session.flush()


def benchmark_batch(
    settings: Settings,
    session_factory: sessionmaker[Session],
    scoring: ScoringService,
    n: int = 10_000,
    via_queue: bool = False,
    keep: bool = False,
) -> dict:
    """Score n synthetic leads as one batch job, then run the same job again to show that the
    repeat adds no predictions."""
    with session_scope(session_factory) as session:
        _remove_benchmark_tenant(session)
        tenant = Tenant(
            slug=BENCHMARK_SLUG,
            name="Benchmark (simulated)",
            api_key_hash=hash_api_key(secrets.token_urlsafe(32)),  # nobody can call the API as it
            model_scope=GLOBAL_SCOPE,
            data_source="synthetic",
        )
        session.add(tenant)
        session.flush()
        frame = clean_leads(generate_leads(n, seed=settings.random_seed + 1))
        now = utcnow()
        session.execute(
            insert(Lead),
            [
                {
                    "tenant_id": tenant.id,
                    "external_id": str(r["prospect_id"]),
                    "attributes": clean_attributes(r),
                    "created_at": now,
                    "updated_at": now,
                }
                for r in frame.to_dict(orient="records")
            ],
        )
        job_id = create_job(session, tenant).id
        tenant_id = tenant.id

    def count_predictions() -> int:
        with session_scope(session_factory) as session:
            return int(
                session.scalar(
                    select(func.count())
                    .select_from(Prediction)
                    .where(Prediction.tenant_id == tenant_id)
                )
            )

    def run(label: str) -> dict:
        started = time.perf_counter()
        if via_queue:
            from leadscore.worker.queue import RQBatchRunner

            with session_scope(session_factory) as session:
                runs_before = session.get(BatchJob, job_id).runs
            RQBatchRunner(settings.redis_url, settings.queue_name).submit(job_id)
            # Wait for this run to finish. A repeated job still shows the previous run's
            # "succeeded" until the worker picks it up, so the status alone isn't enough: the
            # worker counts every run in `runs`.
            while True:
                time.sleep(0.25)
                with session_scope(session_factory) as session:
                    job = session.get(BatchJob, job_id)
                    status, runs = job.status, job.runs
                if runs > runs_before and status not in ACTIVE_STATUSES:
                    break
                if time.perf_counter() - started > QUEUE_TIMEOUT_SECONDS:
                    raise RuntimeError(
                        f"Batch job {job_id} didn't finish within {QUEUE_TIMEOUT_SECONDS} s. "
                        "Is the worker service running? (docker compose ps)"
                    )
            chunk_seconds: list[float] = []
            retries = None
        else:
            summary = run_batch_job(job_id, session_factory, scoring, settings)
            status, chunk_seconds, retries = summary.status, summary.chunk_seconds, summary.retries
        wall = time.perf_counter() - started
        with session_scope(session_factory) as session:
            job = session.get(BatchJob, job_id)
            worker_seconds = (job.finished_at - job.started_at).total_seconds()
            model = f"{job.model_scope} v{job.model_version}"
            job_runs = job.runs
        result = {
            "run": label,
            "status": status,
            "job_runs": job_runs,
            "wall_seconds": round(wall, 2),
            "worker_seconds": round(worker_seconds, 2),
            "leads_per_second": round(n / worker_seconds, 1) if worker_seconds else None,
            "predictions_after_run": count_predictions(),
            "model": model,
            "retries": retries,
        }
        if chunk_seconds:
            result["chunk_seconds_median"] = round(statistics.median(chunk_seconds), 3)
            result["chunk_seconds_p95"] = round(float(np.percentile(chunk_seconds, 95)), 3)
        log.info("Benchmark %s: %s", label, result)
        return result

    first = run("first run")
    second = run("same job again")
    with session_scope(session_factory) as session:
        database = session.get_bind().dialect.name
        if not keep:
            _remove_benchmark_tenant(session)

    payload = {
        "generated_at": now_iso(),
        "data_source": "synthetic",
        "leads": n,
        "chunk_size": settings.batch_chunk_size,
        "chunks": -(-n // settings.batch_chunk_size),
        "mode": "RQ worker (queued through Redis)" if via_queue else "in-process (worker function)",
        "database": database,
        "runs": [first, second],
        "duplicates_created_by_repeat": second["predictions_after_run"]
        - first["predictions_after_run"],
        "machine": machine_specs(),
    }
    out = settings.reports_dir / "phase3"
    write_json(out / "batch_benchmark.json", payload)
    lines = [
        "# Batch scoring benchmark",
        "",
        f"Generated by `leadscore benchmark-batch` at {payload['generated_at']}. "
        f"{n:,} synthetic leads, chunks of {settings.batch_chunk_size}, "
        f"{payload['mode']}, {database} database.",
        "",
        "| Run | Status | Times the job has run | Worker time (s) | Leads per second "
        "| Predictions stored after the run |",
        "|---|---|---|---|---|---|",
    ]
    for r in payload["runs"]:
        lines.append(
            f"| {r['run']} | {r['status']} | {r['job_runs']} | {r['worker_seconds']} "
            f"| {r['leads_per_second']} | {r['predictions_after_run']:,} |"
        )
    lines += [
        "",
        f"Running the same job again created **{payload['duplicates_created_by_repeat']}** new "
        "predictions: each prediction is keyed by (lead, model version, input hash).",
        "",
        "Scoring includes the explanation (top 3 reasons) for every lead.",
        "",
        "## Machine",
        "",
        *[f"- {k}: {v}" for k, v in payload["machine"].items()],
    ]
    (out / "batch_benchmark.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return payload


# --- Phase 4: promotion demo -----------------------------------------------------------------
def promotion_demo(
    settings: Settings,
    session_factory: sessionmaker[Session],
    store: ModelStore,
    scope: str = GLOBAL_SCOPE,
    weak_fraction: float = 0.05,
    label_noise: float = 0.3,
) -> dict:
    steps: list[dict] = []

    def record(title: str, fn) -> dict:
        with session_scope(session_factory) as session:
            promotion = fn(session)
            entry = {"step": title, **promotion_dict(promotion)}
        steps.append(entry)
        log.info(
            "%s -> accepted=%s champion %s -> %s",
            title,
            entry["accepted"],
            entry["champion_before"],
            entry["champion_after"],
        )
        return entry

    start_champion = store.get_alias(scope, CHAMPION)
    record(
        f"1. Simulate an early champion trained on {weak_fraction:.0%} of today's labeled leads "
        "(forced)",
        lambda s: retrain(
            s, store, settings, scope, train_fraction=weak_fraction, force=True, note="Demo step 1"
        ),
    )
    full = record(
        "2. Retrain on all labeled data (gate decides)",
        lambda s: retrain(s, store, settings, scope, note="Demo step 2"),
    )
    record(
        f"3. Retrain on corrupted labels ({label_noise:.0%} flipped) (gate decides)",
        lambda s: retrain(s, store, settings, scope, label_noise=label_noise, note="Demo step 3"),
    )
    record(
        "4. Roll back the last promotion", lambda s: rollback(s, store, scope, note="Demo step 4")
    )
    restore_version = full["challenger_version"] if full["accepted"] else start_champion
    record(
        f"5. Restore version {restore_version} manually",
        lambda s: promote(s, store, scope, restore_version, note="Demo step 5"),
    )

    payload = {
        "generated_at": now_iso(),
        "scope": scope,
        "gate": {
            "metric": settings.gate_metric,
            "min_improvement": settings.gate_min_improvement,
            "max_brier_increase": settings.gate_max_brier_increase,
        },
        "champion_at_start": start_champion,
        "champion_at_end": store.get_alias(scope, CHAMPION),
        "steps": steps,
    }
    out = settings.reports_dir / "phase4"
    write_json(out / "promotion_demo.json", payload)
    lines = [
        "# Promotion gate demo",
        "",
        f"Generated by `leadscore promotion-demo --scope {scope}` at {payload['generated_at']}. "
        f"Gate: {settings.gate_metric} must improve by at least {settings.gate_min_improvement} "
        f"and the Brier score may worsen by at most {settings.gate_max_brier_increase}, both "
        "measured on the same validation leads. The test leads are never used by the gate; "
        "each model's test metrics are only reported.",
        "",
        "| Step | Accepted | Champion before | Champion after | Champion capture@20% "
        "| Challenger capture@20% | Champion Brier | Challenger Brier |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for s in steps:
        m = s.get("metrics") or {}
        champ, chall = m.get("champion") or {}, m.get("challenger") or {}
        lines.append(
            f"| {s['step']} | {'yes' if s['accepted'] else 'no'} | {s['champion_before']} "
            f"| {s['champion_after']} | {pct(champ.get('capture_at_20'))} "
            f"| {pct(chall.get('capture_at_20'))} | {fmt(champ.get('brier'))} "
            f"| {fmt(chall.get('brier'))} |"
        )
    lines += [
        "",
        "Capture and Brier columns: both models on the validation leads, as the gate saw them.",
        "",
        "## Reasons logged for each decision",
        "",
    ]
    for s in steps:
        lines.append(f"**{s['step']}**")
        lines += [f"- {r}" for r in s["reasons"]]
        lines.append("")
    (out / "promotion_demo.md").write_text("\n".join(lines), encoding="utf-8")
    return payload


# --- Phase 5: drift demo and CI quality gate -----------------------------------------------------
def drift_demo(
    settings: Settings,
    session_factory: sessionmaker[Session],
    scoring: ScoringService,
    tenant: str = "client-a",
    n: int = 600,
) -> dict:
    with session_scope(session_factory) as session:
        result = simulate_drift(session, scoring, settings, tenant, n=n)
        alerts = session.scalars(
            select(Alert).where(Alert.drift_run_id == result["run"]["id"]).order_by(Alert.id)
        ).all()
        result["alerts"] = [
            {"kind": a.kind, "severity": a.severity, "message": a.message} for a in alerts
        ]
    result["generated_at"] = now_iso()
    out = settings.reports_dir / "phase5"
    write_json(out / "drift_demo.json", result)
    run = result["run"]
    perf = (run.get("summary") or {}).get("performance") or {}
    columns = (run.get("summary") or {}).get("columns") or []
    lines = [
        "# Drift demo",
        "",
        f"Generated by `leadscore simulate-drift --tenant {tenant}` at {result['generated_at']}. "
        f"{result['new_leads']} new **synthetic** leads arrive for {tenant} from a changed "
        "market: more chat and social-media leads, and a chat widget that keeps visitors on the "
        "page longer; long visits now come from confused visitors who rarely buy (concept "
        "drift). The leads are scored, their outcomes are recorded, and the monitoring job "
        "runs. See `leadscore/monitoring/simulate.py`.",
        "",
        "## Result",
        "",
        f"- Drift check: **{run['status']}**. {fmt(run['drift_share'], 2)} of the model's input "
        f"columns drifted (alert threshold {settings.drift_share_threshold}): "
        f"{', '.join(run['drifted_columns']) or 'none'}.",
        f"- Performance check: **{perf.get('status')}**. Capture@20% on "
        f"{perf.get('labeled_leads')} newly labeled leads: {pct(perf.get('capture_at_20'))}; "
        f"the model reached {pct(perf.get('reference_capture_at_20'))} on its test set; "
        f"alert below {pct(perf.get('alert_below'))}.",
        f"- Conversion rate of the new leads: {pct(result['new_leads_conversion_rate'])}; "
        f"their mean score: {pct(result['new_leads_mean_score'])}.",
        "",
        "## Alerts raised",
        "",
        *(
            [f"- **{a['kind']}** ({a['severity']}): {a['message']}" for a in result["alerts"]]
            or ["- none"]
        ),
        "",
        "## Per-column drift (Evidently)",
        "",
        "| Column | Method | Score | Threshold | Drifted |",
        "|---|---|---|---|---|",
        *[
            f"| {c['column']} | {c['method']} | {c['score']:.3g} | {c['threshold']:.3g} "
            f"| {'yes' if c['drifted'] else 'no'} |"
            for c in columns
        ],
        "",
        "The full Evidently HTML report is linked from the CRM admin page (it isn't committed: "
        "it is several megabytes).",
    ]
    (out / "drift_demo.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result


def quality_gate(settings: Settings, min_auc: float, n: int) -> dict:
    """Train on fresh synthetic data and check the test AUC. Used by CI."""
    frame = clean_leads(generate_leads(n, seed=settings.random_seed))
    train, val, test = split_frame(frame, key="prospect_id")
    result = train_scope(GLOBAL_SCOPE, train, val, test, "synthetic", settings)
    metrics = result.bundle.metrics["test"]
    return {
        "generated_at": now_iso(),
        "data_source": "synthetic",
        "leads": n,
        "model": result.bundle.kind,
        "min_auc": min_auc,
        "roc_auc": metrics["roc_auc"],
        "capture_at_20": metrics["capture_at_20"],
        "passed": bool(metrics["roc_auc"] >= min_auc),
    }
