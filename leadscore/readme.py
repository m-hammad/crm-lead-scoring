"""Build the README's results section from the JSON files in reports/, so the README can
never quote a number that no script produced."""

from __future__ import annotations

import json
from pathlib import Path

from leadscore.training.reports import fmt, pct


def _load(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def render_results(reports: Path) -> str:
    lines: list[str] = []
    phase1 = _load(reports / "phase1" / "metrics.json")
    if phase1:
        t = phase1["test"]
        impact = phase1["leakage_impact"]
        lines += [
            f"**Model quality** (data: {phase1['data_source']}, chosen model: "
            f"{phase1['selected_model']}, {t['n']} held-out test leads). "
            "Source: `reports/phase1/metrics.json`.",
            "",
            "| Metric | Value |",
            "|---|---|",
            f"| ROC-AUC | {fmt(t['roc_auc'])} |",
            f"| PR-AUC | {fmt(t['pr_auc'])} |",
            f"| Conversions reached by calling the top 10% / 20% / 30% | "
            f"{pct(t['capture_at_10'])} / {pct(t['capture_at_20'])} / {pct(t['capture_at_30'])} |",
            f"| Best possible for the top 20% (conversion rate {pct(t['base_rate'])}) | "
            f"{pct(t['capture_ceiling_at_20'])} |",
            f"| Brier score (calibration) | {fmt(t['brier'])} |",
            f"| ROC-AUC if the leaky columns were used (not deployable) | "
            f"{fmt(impact['with_leaky']['roc_auc'])} |",
            "",
        ]
    phase2 = _load(reports / "phase2" / "tenant_models.json")
    if phase2:
        lines += [
            "**Per-tenant models** (simulated tenants). The choice is made on each tenant's "
            "validation leads; test leads are shown for information. "
            "Source: `reports/phase2/tenant_models.json`.",
            "",
            "| Tenant | Labeled leads | Own model's gain, validation (90% interval) "
            "| Capture@20% on test, global / own | Uses |",
            "|---|---|---|---|---|",
        ]
        for r in phase2["tenants"]:
            interval = r.get("gain_90_interval")
            gain = "–"
            if interval:
                gain = f"{r['gain']:+.3f} ({interval[0]:+.3f} to {interval[1]:+.3f})"
            lines.append(
                f"| {r['name']} | {r['labeled_leads']} | {gain} | "
                f"{pct((r.get('global_test') or {}).get('capture_at_20'))} / "
                f"{pct((r.get('own_test') or {}).get('capture_at_20'))} | {r['decision']} |"
            )
        lines.append("")
    phase3 = _load(reports / "phase3" / "batch_benchmark.json")
    if phase3:
        first, second = phase3["runs"]
        lines += [
            f"**Batch scoring**: {phase3['leads']:,} synthetic leads in "
            f"{first['worker_seconds']} s ({first['leads_per_second']} leads/s, "
            f"{phase3['mode']}); repeating the job created "
            f"{phase3['duplicates_created_by_repeat']} duplicate predictions. "
            "Source: `reports/phase3/batch_benchmark.json`.",
            "",
        ]
    phase4 = _load(reports / "phase4" / "promotion_demo.json")
    if phase4:
        lines += [
            "**Promotion gate demo**. Source: `reports/phase4/promotion_demo.json`.",
            "",
            "| Step | Accepted |",
            "|---|---|",
            *[f"| {s['step']} | {'yes' if s['accepted'] else 'no'} |" for s in phase4["steps"]],
            "",
        ]
    drift = _load(reports / "phase5" / "drift_demo.json")
    if drift:
        run = drift["run"]
        kinds = ", ".join(a["kind"] for a in drift["alerts"]) or "none"
        lines += [
            f"**Drift demo**: {fmt(run['drift_share'], 2)} of input columns drifted "
            f"({', '.join(run['drifted_columns'])}); alerts raised: {kinds}. "
            "Source: `reports/phase5/drift_demo.json`.",
            "",
        ]
    load = _load(reports / "phase5" / "load_test.json")
    if load:
        r = load["results"]
        lines += [
            f"**Load test** (`POST /v1/score`, {load['users']} concurrent clients for "
            f"{load['duration_seconds']} s on one machine): median {r['p50_ms']:g} ms, "
            f"p95 {r['p95_ms']:g} ms, p99 {r['p99_ms']:g} ms, {r['requests_per_second']} "
            f"requests/s, {r['failures']} failures in {r['requests']:,} requests. Machine specs "
            "and setup: `reports/phase5/load_test.md`. Source: `reports/phase5/load_test.json`.",
            "",
        ]
    return "\n".join(lines).rstrip() or "No reports have been generated yet."
