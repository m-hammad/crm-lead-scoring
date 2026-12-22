"""Command line. Locally: `uv run leadscore --help`.
In Docker: `docker compose run --rm tools leadscore ...`."""

from __future__ import annotations

import base64
import json
import logging
import re
import secrets
from pathlib import Path
from typing import Annotated

import typer

from leadscore.config import PROJECT_ROOT, Settings, get_settings

app = typer.Typer(
    help="Lead scoring: training, model lifecycle, monitoring and demos.",
    no_args_is_help=True,
    add_completion=False,
)


def _setup() -> Settings:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    return get_settings()


def _context(settings: Settings):
    from leadscore.db.session import make_session_factory
    from leadscore.registry.factory import make_store
    from leadscore.scoring import ScoringService

    store = make_store(settings)
    return make_session_factory(settings.database_url), store, ScoringService(store, 0)


def _fail(message: str) -> None:
    typer.secho(message, fg=typer.colors.RED, err=True)
    raise typer.Exit(1)


@app.command("init-env")
def init_env(
    force: Annotated[bool, typer.Option(help="Overwrite an existing .env")] = False,
) -> None:
    """Create .env from .env.example with new random keys. The keys are never printed."""
    target, example = PROJECT_ROOT / ".env", PROJECT_ROOT / ".env.example"
    if target.exists() and not force:
        _fail(".env already exists; nothing changed. Use --force to replace it (new keys).")
    from leadscore.data.tenants import ALL_TENANTS

    values = {
        "POSTGRES_PASSWORD": secrets.token_urlsafe(24),
        "ADMIN_API_KEY": secrets.token_urlsafe(32),
        "TENANT_API_KEYS": ",".join(f"{t.slug}:{secrets.token_urlsafe(32)}" for t in ALL_TENANTS),
        "CRM_APP_KEY": "base64:" + base64.b64encode(secrets.token_bytes(32)).decode(),
    }
    lines = []
    for line in example.read_text(encoding="utf-8").splitlines():
        key = line.split("=", 1)[0].strip()
        lines.append(f"{key}={values[key]}" if key in values and "=" in line else line)
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    typer.echo("Created .env with new random keys (not shown). It is git-ignored; keep it private.")


@app.command("generate-synthetic")
def generate_synthetic(
    n: int = 9240, seed: int = 42, out: Path = PROJECT_ROOT / "data" / "raw" / "synthetic_leads.csv"
) -> None:
    """Write synthetic leads with the same columns as Leads.csv."""
    from leadscore.data.synthetic import generate_leads

    out.parent.mkdir(parents=True, exist_ok=True)
    generate_leads(n, seed=seed).to_csv(out, index=False)
    typer.echo(f"Wrote {n} synthetic leads to {out}")


@app.command("train-baseline")
def train_baseline(
    synthetic: Annotated[
        bool, typer.Option(help="Use generated data instead of Leads.csv")
    ] = False,
) -> None:
    """Phase 1: leakage audit, model selection, evaluation; registers the global model."""
    settings = _setup()
    from leadscore.data.load import DataMissingError, load_dataset
    from leadscore.pipeline import run_phase1

    try:
        dataset = load_dataset(settings, synthetic=synthetic)
    except DataMissingError as exc:
        _fail(str(exc))
    factory, store, _ = _context(settings)
    payload = run_phase1(settings, factory, store, dataset)
    typer.echo(json.dumps({"model": payload["selected_model"], "test": payload["test"]}, indent=2))


@app.command("seed-db")
def seed_db(synthetic: bool = False) -> None:
    """Create the simulated tenants and load the leads into the database."""
    settings = _setup()
    from leadscore.data.load import DataMissingError, load_dataset
    from leadscore.db.session import session_scope
    from leadscore.seed import SeedError, seed_leads, sync_tenants

    try:
        dataset = load_dataset(settings, synthetic=synthetic)
    except DataMissingError as exc:
        _fail(str(exc))
    factory, _, _ = _context(settings)
    try:
        with session_scope(factory) as session:
            tenants = sync_tenants(session, settings, dataset.source)
            result = seed_leads(session, tenants, dataset, settings)
    except SeedError as exc:
        _fail(str(exc))
    typer.echo(result.get("note") or f"Added {result['seeded']} leads.")


@app.command("train-tenants")
def train_tenants() -> None:
    """Phase 2: train each tenant's model; keep it only if it is clearly better (validation)."""
    settings = _setup()
    from leadscore.lifecycle import LifecycleError
    from leadscore.pipeline import run_phase2

    factory, store, _ = _context(settings)
    try:
        rows = run_phase2(settings, factory, store)
    except LifecycleError as exc:
        _fail(str(exc))
    for r in rows:
        typer.echo(f"{r['tenant']}: {r['decision']} - {r['reason']}")


@app.command()
def bootstrap(
    synthetic: Annotated[
        bool | None,
        typer.Option(
            "--synthetic/--real", help="Default: real Leads.csv if present, else synthetic"
        ),
    ] = None,
) -> None:
    """Seed, train, score and run a first monitoring check. Each step is skipped if done."""
    settings = _setup()
    from leadscore.data.load import DataMissingError
    from leadscore.pipeline import bootstrap as run_bootstrap
    from leadscore.seed import SeedError

    try:
        run_bootstrap(settings, synthetic)
    except (SeedError, DataMissingError) as exc:
        _fail(str(exc))


@app.command()
def rescore(tenant: str, via_queue: bool = False) -> None:
    """Rescore all of a tenant's leads (in-process, or through the RQ worker)."""
    settings = _setup()
    from leadscore.batch import create_job, run_batch_job
    from leadscore.db.repo import tenant_by_slug
    from leadscore.db.session import session_scope

    factory, _, scoring = _context(settings)
    with session_scope(factory) as session:
        record = tenant_by_slug(session, tenant)
        if record is None:
            _fail(f"Unknown tenant '{tenant}'.")
        job_id = create_job(session, record).id
    if via_queue:
        from leadscore.worker.queue import RQBatchRunner

        RQBatchRunner(settings.redis_url, settings.queue_name).submit(job_id)
        typer.echo(f"Queued batch job {job_id}.")
    else:
        summary = run_batch_job(job_id, factory, scoring, settings)
        typer.echo(
            f"Job {job_id}: {summary.status}, {summary.total} leads in {summary.seconds:.1f}s"
        )


@app.command("benchmark-batch")
def benchmark_batch(n: int = 10_000, via_queue: bool = False, keep: bool = False) -> None:
    """Phase 3: time a batch job over n synthetic leads, run it twice, report duplicates."""
    settings = _setup()
    from leadscore.demos import benchmark_batch as run

    factory, _, scoring = _context(settings)
    payload = run(settings, factory, scoring, n=n, via_queue=via_queue, keep=keep)
    typer.echo(json.dumps(payload["runs"], indent=2))


@app.command()
def retrain(
    scope: str = "global",
    train_fraction: Annotated[float, typer.Option(min=0.05, max=1.0)] = 1.0,
    label_noise: Annotated[float, typer.Option(min=0.0, max=0.5)] = 0.0,
    force: Annotated[bool, typer.Option(help="Promote even if the gate rejects")] = False,
) -> None:
    """Phase 4: train a challenger on the latest labeled data and run it through the gate."""
    settings = _setup()
    from leadscore.db.session import session_scope
    from leadscore.lifecycle import LifecycleError, promotion_dict
    from leadscore.lifecycle import retrain as run

    factory, store, _ = _context(settings)
    try:
        with session_scope(factory) as session:
            result = promotion_dict(
                run(session, store, settings, scope, train_fraction, label_noise, force)
            )
    except LifecycleError as exc:
        _fail(str(exc))
    typer.echo(
        ("ACCEPTED" if result["accepted"] else "REJECTED")
        + f": version {result['challenger_version']}"
    )
    for reason in result["reasons"]:
        typer.echo(f"  - {reason}")


@app.command()
def rollback(scope: str = "global") -> None:
    """Phase 4: restore the champion that was in place before the current one."""
    settings = _setup()
    from leadscore.db.session import session_scope
    from leadscore.lifecycle import LifecycleError
    from leadscore.lifecycle import rollback as run

    factory, store, _ = _context(settings)
    try:
        with session_scope(factory) as session:
            promotion = run(session, store, scope)
            typer.echo(promotion.reasons[0])
    except LifecycleError as exc:
        _fail(str(exc))


@app.command()
def promote(scope: str, version: str) -> None:
    """Make a registered version the champion (manual, recorded as such)."""
    settings = _setup()
    from leadscore.db.session import session_scope
    from leadscore.lifecycle import LifecycleError
    from leadscore.lifecycle import promote as run

    factory, store, _ = _context(settings)
    try:
        with session_scope(factory) as session:
            typer.echo(run(session, store, scope, version).reasons[0])
    except LifecycleError as exc:
        _fail(str(exc))


@app.command("promotion-demo")
def promotion_demo(
    scope: str = "global",
    weak_fraction: Annotated[float, typer.Option(min=0.05, max=1.0)] = 0.05,
) -> None:
    """Phase 4: one forced, one accepted and one rejected promotion, a rollback and a restore."""
    settings = _setup()
    from leadscore.demos import promotion_demo as run

    factory, store, _ = _context(settings)
    payload = run(settings, factory, store, scope, weak_fraction=weak_fraction)
    for step in payload["steps"]:
        typer.echo(f"{step['step']}: {'accepted' if step['accepted'] else 'rejected'}")


@app.command()
def monitor() -> None:
    """Phase 5: run the drift and performance checks for every tenant now."""
    settings = _setup()
    from leadscore.monitoring.scheduler import run_once

    factory, _, scoring = _context(settings)
    for r in run_once(factory, scoring, settings):
        typer.echo(
            f"{r['tenant']}: {r['status']} (drift share {r['drift_share']}, {r['n_current']} rows)"
        )


@app.command("simulate-drift")
def simulate_drift(tenant: str = "client-a", n: int = 600) -> None:
    """Phase 5: add drifted synthetic leads, score them, record outcomes, run monitoring."""
    settings = _setup()
    from leadscore.demos import drift_demo

    factory, _, scoring = _context(settings)
    result = drift_demo(settings, factory, scoring, tenant=tenant, n=n)
    typer.echo(f"Drift check: {result['run']['status']}; alerts: {len(result['alerts'])}")
    for alert in result["alerts"]:
        typer.echo(f"  - {alert['kind']}: {alert['message']}")


@app.command()
def scheduler() -> None:
    """Run the monitoring checks forever, every SCHEDULER_INTERVAL_SECONDS."""
    settings = _setup()
    from leadscore.monitoring.scheduler import run_forever
    from leadscore.scoring import ScoringService

    factory, store, _ = _context(settings)
    run_forever(factory, ScoringService(store, settings.model_refresh_seconds), settings)


@app.command("quality-gate")
def quality_gate(min_auc: float = 0.75, n: int = 6000, out: Path | None = None) -> None:
    """CI: train on synthetic data and fail if the test ROC-AUC is below --min-auc."""
    settings = _setup()
    from leadscore.demos import quality_gate as run
    from leadscore.training.reports import write_json

    result = run(settings, min_auc, n)
    write_json(out or settings.reports_dir / "phase5" / "quality_gate.json", result)
    message = f"Test ROC-AUC {result['roc_auc']:.3f} (minimum {min_auc}) on {n} synthetic leads"
    if not result["passed"]:
        _fail("QUALITY GATE FAILED: " + message)
    typer.echo("Quality gate passed: " + message)


@app.command("reload-api")
def reload_api() -> None:
    """Ask the running API to check for new champion models now."""
    settings = _setup()
    import httpx

    if not settings.admin_api_key:
        _fail("ADMIN_API_KEY is not set (see .env).")
    response = httpx.post(
        f"{settings.api_base_url}/v1/admin/reload",
        headers={"X-Admin-Key": settings.admin_api_key},
        timeout=30,
    )
    if response.status_code != 200:
        _fail(f"Reload failed: HTTP {response.status_code}")
    typer.echo(json.dumps(response.json(), indent=2))


@app.command("readme-results")
def readme_results() -> None:
    """Rewrite the README results table from the JSON files in reports/."""
    from leadscore.readme import render_results

    readme = PROJECT_ROOT / "README.md"
    text = readme.read_text(encoding="utf-8")
    block = render_results(PROJECT_ROOT / "reports")
    new = re.sub(
        r"<!-- results:start -->.*<!-- results:end -->",
        lambda _: f"<!-- results:start -->\n{block}\n<!-- results:end -->",
        text,
        flags=re.DOTALL,
    )
    if new == text and "<!-- results:start -->" not in text:
        _fail("README.md has no <!-- results:start --> / <!-- results:end --> markers.")
    readme.write_text(new, encoding="utf-8")
    typer.echo("README results updated from reports/.")


if __name__ == "__main__":
    app()
