"""Loading and cleaning the two MoleculeNet regression datasets.

ESOL (Delaney) : aqueous solubility, log mol/L.
Lipophilicity  : octanol/water distribution coefficient logD at pH 7.4, from ChEMBL.

Both are distributed with DeepChem/MoleculeNet (MIT licence). The raw CSVs are
committed under ``data/raw/`` so that the whole project runs offline;
``scripts/download_data.py`` refetches them from the original URLs.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

log = logging.getLogger(__name__)

# RDKit prints parse failures on stderr; we count them ourselves instead.
RDLogger.DisableLog("rdApp.*")

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = REPO_ROOT / "data" / "raw"

DATASETS = {
    "esol": {
        "filename": "delaney-processed.csv",
        "url": (
            "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/"
            "delaney-processed.csv"
        ),
        "smiles_column": "smiles",
        "target_column": "measured log solubility in mols per litre",
        "label": "ESOL (log solubility, log mol/L)",
        "unit": "log mol/L",
    },
    "lipo": {
        "filename": "Lipophilicity.csv",
        "url": (
            "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/"
            "Lipophilicity.csv"
        ),
        "smiles_column": "smiles",
        "target_column": "exp",
        "label": "Lipophilicity (logD at pH 7.4)",
        "unit": "log units",
    },
}


@dataclass
class Dataset:
    """A cleaned dataset: parallel arrays of SMILES and targets."""

    name: str
    smiles: np.ndarray  # canonical SMILES, one per molecule
    y: np.ndarray  # float targets
    label: str
    unit: str
    report: dict

    def __len__(self) -> int:
        return len(self.smiles)


def canonical_smiles(smiles: str) -> str | None:
    """Canonical SMILES, or None if RDKit cannot parse the string."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol)


def clean_frame(
    frame: pd.DataFrame, smiles_column: str, target_column: str
) -> tuple[pd.DataFrame, dict]:
    """Canonicalise SMILES, drop unparseable rows, average duplicate molecules.

    Duplicates are a real problem in both of these sets: if the same molecule
    appears twice and one copy lands in train and the other in test, every
    split looks easier than it is. We collapse duplicates to their mean target
    before splitting, and record how far apart the duplicate measurements were.
    """
    n_rows = len(frame)
    work = frame[[smiles_column, target_column]].copy()
    work.columns = ["raw_smiles", "y"]
    work["y"] = pd.to_numeric(work["y"], errors="coerce")

    work["smiles"] = work["raw_smiles"].map(canonical_smiles)
    n_unparseable = int(work["smiles"].isna().sum())
    n_missing_y = int(work["y"].isna().sum())
    work = work.dropna(subset=["smiles", "y"])

    grouped = work.groupby("smiles", sort=True)["y"]
    spread = grouped.max() - grouped.min()
    duplicated = grouped.size() > 1
    n_duplicate_groups = int(duplicated.sum())
    n_duplicate_rows = int(grouped.size()[duplicated].sum() - n_duplicate_groups)
    max_duplicate_spread = float(spread[duplicated].max()) if n_duplicate_groups else 0.0

    cleaned = grouped.mean().reset_index()

    report = {
        "rows_in_file": n_rows,
        "unparseable_smiles": n_unparseable,
        "missing_target": n_missing_y,
        "duplicate_molecules": n_duplicate_groups,
        "rows_removed_as_duplicates": n_duplicate_rows,
        "max_spread_between_duplicates": max_duplicate_spread,
        "molecules_kept": len(cleaned),
    }
    return cleaned, report


def load_dataset(name: str, raw_dir: Path | None = None) -> Dataset:
    """Load and clean one of ``esol`` or ``lipo``."""
    if name not in DATASETS:
        raise KeyError(f"unknown dataset {name!r}; choose from {sorted(DATASETS)}")
    spec = DATASETS[name]
    raw_dir = Path(raw_dir) if raw_dir is not None else RAW_DIR
    path = raw_dir / spec["filename"]
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing; run `python scripts/download_data.py` first"
        )

    frame = pd.read_csv(path)
    cleaned, report = clean_frame(frame, spec["smiles_column"], spec["target_column"])
    log.info("%s: %s", name, report)
    return Dataset(
        name=name,
        smiles=cleaned["smiles"].to_numpy(),
        y=cleaned["y"].to_numpy(dtype=float),
        label=spec["label"],
        unit=spec["unit"],
        report=report,
    )
