"""Refetch the raw MoleculeNet CSVs into data/raw/.

The files are small and committed to the repository, so this is only needed if
you want to check them against the source.
"""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from molprop.data import DATASETS, RAW_DIR  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RAW_DIR)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name, spec in DATASETS.items():
        target = args.out / spec["filename"]
        print(f"{name}: {spec['url']} -> {target}")
        urllib.request.urlretrieve(spec["url"], target)
        print(f"  {target.stat().st_size} bytes")


if __name__ == "__main__":
    main()
