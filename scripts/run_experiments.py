"""Run the whole models x splits x seeds matrix and write results/.

Outputs (all CSV/JSON, all committed):
    results/runs.csv              one row per dataset x split x model x seed
    results/summary.csv           mean +- std over seeds, with the RMSE change
    results/predictions.csv.gz    one row per test molecule per run
    results/error_by_similarity.csv
    results/split_stats.csv       group counts for the scaffold/cluster splits
    results/cutoff_sensitivity.csv
    results/dataset_report.json   cleaning counts for each dataset
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from molprop import applicability, evaluate, features, models, splits  # noqa: E402
from molprop.data import load_dataset  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS = REPO_ROOT / "results"

CUTOFFS = (0.4, 0.5, 0.6, 0.65, 0.7)


def cutoff_sensitivity(dataset, X, fps, seeds, model_name="gradient_boosting"):
    """How much does the cluster split's difficulty depend on the cutoff?"""
    rows = []
    for cutoff in CUTOFFS:
        groups = splits.butina_groups(fps, cutoff)
        stats = splits.group_statistics(groups)
        for seed in seeds:
            train_idx, test_idx = splits.split_by_groups(groups, seed)
            model = models.build_model(model_name, seed=seed)
            model.fit(X[train_idx], dataset.y[train_idx])
            pred = model.predict(X[test_idx])
            sim = applicability.nearest_training_similarity(
                [fps[i] for i in test_idx], [fps[i] for i in train_idx]
            )
            rows.append(
                {
                    "dataset": dataset.name,
                    "model": model_name,
                    "cutoff": cutoff,
                    "seed": seed,
                    "rmse": evaluate.rmse(dataset.y[test_idx], pred),
                    "mean_nn_similarity": float(sim.mean()),
                    "n_test": len(test_idx),
                    **stats,
                }
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=["esol", "lipo"])
    parser.add_argument("--seeds", type=int, nargs="+", default=list(evaluate.DEFAULT_SEEDS))
    parser.add_argument("--out", type=Path, default=RESULTS)
    parser.add_argument("--skip-cutoff-sweep", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.WARNING if args.quiet else logging.INFO,
        format="%(asctime)s %(message)s",
        datefmt="%H:%M:%S",
    )
    args.out.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()
    all_runs, all_preds, all_stats, all_cutoff = [], [], [], []
    reports = {}

    for name in args.datasets:
        dataset = load_dataset(name)
        reports[name] = dataset.report
        result = evaluate.run_dataset(dataset, seeds=tuple(args.seeds))
        all_runs.append(result.runs)
        all_preds.append(result.predictions)
        all_stats.append(result.split_stats)

        if not args.skip_cutoff_sweep:
            X, fps = features.featurise(dataset.smiles)
            all_cutoff.extend(cutoff_sensitivity(dataset, X, fps, tuple(args.seeds)))

    runs = pd.concat(all_runs, ignore_index=True)
    preds = pd.concat(all_preds, ignore_index=True)
    summary = evaluate.degradation(evaluate.summarise(runs))

    error_bins = (
        preds.groupby(["dataset", "split", "model"], sort=False)
        .apply(applicability.error_by_similarity, include_groups=False)
        .reset_index()
        .drop(columns=[c for c in ["level_3"] if c in ["level_3"]], errors="ignore")
    )

    runs.to_csv(args.out / "runs.csv", index=False)
    summary.to_csv(args.out / "summary.csv", index=False)
    preds.to_csv(args.out / "predictions.csv.gz", index=False, compression="gzip")
    error_bins.to_csv(args.out / "error_by_similarity.csv", index=False)
    pd.concat(all_stats, ignore_index=True).to_csv(args.out / "split_stats.csv", index=False)
    if all_cutoff:
        pd.DataFrame(all_cutoff).to_csv(args.out / "cutoff_sensitivity.csv", index=False)

    elapsed = time.perf_counter() - t_start
    with open(args.out / "dataset_report.json", "w") as handle:
        json.dump(
            {
                "datasets": reports,
                "seeds": args.seeds,
                "test_fraction": splits.DEFAULT_TEST_FRACTION,
                "butina_cutoff": splits.BUTINA_CUTOFF,
                "fingerprint": {"radius": features.FP_RADIUS, "bits": features.FP_BITS},
                "descriptors": features.DESCRIPTOR_NAMES,
                "total_runtime_seconds": elapsed,
            },
            handle,
            indent=2,
        )

    print(f"\nDone in {elapsed / 60:.1f} min. Wrote {args.out}/")
    with pd.option_context("display.width", 200, "display.max_rows", 100):
        print(
            summary[
                ["dataset", "split", "model", "rmse_mean", "rmse_std", "rmse_change_pct"]
            ].round(3).to_string(index=False)
        )


if __name__ == "__main__":
    main()
