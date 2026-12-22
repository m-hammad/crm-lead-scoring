"""Load the lead dataset: the real Kaggle file, or clearly labelled synthetic data."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from leadscore.config import Settings
from leadscore.data.clean import clean_leads
from leadscore.data.synthetic import generate_leads

DOWNLOAD_HELP = (
    "Leads.csv not found at {path}.\n"
    "Download the Kaggle 'Lead Scoring Dataset' (X Education) and save Leads.csv there,\n"
    "or re-run the command with --synthetic to use generated data (reports will say so)."
)


class DataMissingError(FileNotFoundError):
    pass


@dataclass
class LeadDataset:
    frame: pd.DataFrame
    source: str  # "kaggle" or "synthetic"
    path: Path


def load_dataset(
    settings: Settings, synthetic: bool = False, n_synthetic: int = 9240
) -> LeadDataset:
    if synthetic:
        path = settings.synthetic_data_path
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            generate_leads(n_synthetic, seed=settings.random_seed).to_csv(path, index=False)
        return LeadDataset(clean_leads(pd.read_csv(path)), "synthetic", path)

    path = settings.data_path
    if not path.exists():
        raise DataMissingError(DOWNLOAD_HELP.format(path=path))
    return LeadDataset(clean_leads(pd.read_csv(path)), "kaggle", path)
