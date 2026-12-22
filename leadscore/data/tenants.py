"""Simulated client companies (tenants).

The public dataset comes from a single company. To build and test a multi-tenant system, the
leads are split into fictional client companies with different lead mixes:

- client-a: mostly landing-page leads from Google and direct traffic;
- client-b: mostly API leads from chat and organic search;
- client-c: more form leads from references and partner websites (high-converting);
- client-d: a new client with only ~150 leads, to exercise the cold-start fallback.

Assignment is random but weighted by each tenant's affinity for the lead's origin and source,
so the mixes differ while every tenant still sees some of everything. Nothing here describes
a real company.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class TenantSpec:
    slug: str
    name: str
    origin_affinity: dict[str, float] = field(default_factory=dict)
    source_affinity: dict[str, float] = field(default_factory=dict)


TENANTS = [
    TenantSpec(
        "client-a",
        "Client A (simulated)",
        {"Landing Page Submission": 1.5},
        {"Google": 0.8, "Direct Traffic": 0.8},
    ),
    TenantSpec(
        "client-b",
        "Client B (simulated)",
        {"API": 1.5},
        {"Olark Chat": 1.0, "Organic Search": 0.8},
    ),
    TenantSpec(
        "client-c",
        "Client C (simulated)",
        {"Lead Add Form": 2.5, "Lead Import": 1.0},
        {"Reference": 1.5, "Welingak Website": 1.5, "Referral Sites": 1.0},
    ),
]
NEW_TENANT = TenantSpec("client-d", "Client D, new (simulated)")
ALL_TENANTS = [*TENANTS, NEW_TENANT]
TENANT_NAMES = {t.slug: t.name for t in ALL_TENANTS}


# Salt for this module's random stream. Without it, the synthetic generator and this function
# drew the *same* uniform numbers from the same seed, and the generator had used them to pick
# each lead's origin, so the "random" tenant split was fully decided by origin.
_STREAM = 0x7E4A47


def assign_tenants(df: pd.DataFrame, seed: int = 42, new_tenant_size: int = 150) -> pd.Series:
    rng = np.random.default_rng([seed, _STREAM])
    scores = np.column_stack(
        [
            df["lead_origin"].map(t.origin_affinity).fillna(0.0).to_numpy()
            + df["lead_source"].map(t.source_affinity).fillna(0.0).to_numpy()
            for t in TENANTS
        ]
    )
    weights = np.exp(scores)
    probs = weights / weights.sum(axis=1, keepdims=True)
    cumulative = probs.cumsum(axis=1)
    draws = rng.random(len(df))[:, None]
    index = (draws > cumulative).sum(axis=1)
    slugs = np.array([t.slug for t in TENANTS], dtype=object)[index]

    new_rows = rng.choice(len(df), size=min(new_tenant_size, len(df)), replace=False)
    slugs[new_rows] = NEW_TENANT.slug
    return pd.Series(slugs, index=df.index, name="tenant")


def tenant_summary(df: pd.DataFrame, tenants: pd.Series) -> list[dict]:
    rows = []
    for slug in [t.slug for t in ALL_TENANTS]:
        part = df[tenants == slug]
        if part.empty:
            continue
        rows.append(
            {
                "tenant": slug,
                "name": TENANT_NAMES[slug],
                "leads": int(len(part)),
                "conversion_rate": round(float(part["converted"].mean()), 4),
                "top_origins": part["lead_origin"]
                .value_counts(normalize=True)
                .head(3)
                .round(3)
                .to_dict(),
                "top_sources": part["lead_source"]
                .value_counts(normalize=True)
                .head(3)
                .round(3)
                .to_dict(),
            }
        )
    return rows


def write_tenant_report(summary: list[dict], out_dir: Path, data_source: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "tenants.json").write_text(
        json.dumps({"data_source": data_source, "tenants": summary}, indent=2), encoding="utf-8"
    )
    lines = [
        "# Simulated client companies",
        "",
        f"Data source: **{data_source}**. These tenants are simulated by splitting one dataset;",
        "see `leadscore/data/tenants.py` for the rule.",
        "",
        "| Tenant | Leads | Conversion rate | Top origins | Top sources |",
        "|---|---|---|---|---|",
    ]
    for row in summary:
        origins = ", ".join(f"{k} {v:.0%}" for k, v in row["top_origins"].items())
        sources = ", ".join(f"{k} {v:.0%}" for k, v in row["top_sources"].items())
        lines.append(
            f"| {row['name']} | {row['leads']} | {row['conversion_rate']:.1%} "
            f"| {origins} | {sources} |"
        )
    (out_dir / "tenants.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
