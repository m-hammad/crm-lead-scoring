"""Application settings, read from environment variables (see .env.example).

Every tunable number lives here so it can be explained and changed in one place.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- Storage -------------------------------------------------------------------------
    database_url: str = f"sqlite:///{(PROJECT_ROOT / 'artifacts' / 'leadscore.db').as_posix()}"
    redis_url: str = "redis://localhost:6379/0"
    data_path: Path = PROJECT_ROOT / "data" / "raw" / "Leads.csv"
    synthetic_data_path: Path = PROJECT_ROOT / "data" / "raw" / "synthetic_leads.csv"
    artifacts_dir: Path = PROJECT_ROOT / "artifacts"
    reports_dir: Path = PROJECT_ROOT / "reports"

    # --- Model store: "local" (files under artifacts/models) or "mlflow" -----------------
    model_store: str = "local"
    mlflow_tracking_uri: str | None = None
    mlflow_experiment: str = "leadscore"

    # --- Security --------------------------------------------------------------------------
    # Admin key protects reload, alerts and drift reports. Empty = admin endpoints disabled.
    admin_api_key: str = ""
    # Demo tenants and their API keys: "client-a:KEY,client-b:KEY,...". Only hashes are stored.
    tenant_api_keys: str = ""

    # --- Score bands -----------------------------------------------------------------------
    # Bands are defined as shares of leads, not fixed probabilities: "hot" is the top 20% by
    # score, because a sales team can usually call about a fifth of its leads promptly.
    # "warm" is the next 30%. The probability cut-offs are computed per model at training time.
    band_hot_share: float = 0.20
    band_warm_share: float = 0.30

    # --- Multi-tenancy ------------------------------------------------------------------------
    # A tenant needs this many labeled leads before it gets its own model. At a ~38%
    # conversion rate, 1,000 leads leave ~75 conversions in a 20% validation split: roughly
    # the smallest set where the per-tenant vs global comparison isn't dominated by noise.
    min_tenant_labeled_leads: int = 1000
    # On the tenant's validation leads, its own model must beat the global one by more than
    # this (capture@20%), AND the lower end of the gain's 90% bootstrap interval must be above
    # zero. The margin is the gate's; the interval is what tells a real gain from noise.
    tenant_model_min_gain: float = 0.005

    # --- Promotion gate ----------------------------------------------------------------------
    # Higher is better for these; the per-tenant bootstrap interval uses the same share.
    gate_metric: Literal["capture_at_10", "capture_at_20", "capture_at_30"] = "capture_at_20"
    gate_min_improvement: float = 0.005
    gate_max_brier_increase: float = 0.005

    # --- Batch scoring --------------------------------------------------------------------------
    batch_chunk_size: int = 500
    batch_max_retries: int = 3
    batch_retry_backoff_seconds: float = 0.5
    queue_name: str = "leadscore"

    # --- Monitoring ------------------------------------------------------------------------------
    drift_share_threshold: float = 0.3
    drift_min_rows: int = 100
    drift_window_days: int = 30
    drift_max_rows: int = 5000
    capture_alert_drop: float = 0.10
    performance_min_labeled: int = 100
    scheduler_interval_seconds: int = 3600

    # --- Serving -----------------------------------------------------------------------------
    # How often each API worker checks whether a tenant's champion model changed.
    model_refresh_seconds: float = 30.0
    api_base_url: str = "http://localhost:8000"

    random_seed: int = 42

    def tenant_keys(self) -> dict[str, str]:
        """Parse TENANT_API_KEYS into {slug: key}."""
        pairs: dict[str, str] = {}
        for item in self.tenant_api_keys.split(","):
            item = item.strip()
            if not item:
                continue
            slug, _, key = item.partition(":")
            if slug and key:
                pairs[slug.strip()] = key.strip()
        return pairs


@lru_cache
def get_settings() -> Settings:
    return Settings()
