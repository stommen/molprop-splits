"""Running the models x splits x seeds matrix and scoring it."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import applicability, features, models, splits

log = logging.getLogger(__name__)

DEFAULT_SEEDS = (0, 1, 2, 3, 4)


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true)
    ss_res = float(np.sum((y_true - np.asarray(y_pred)) ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")


@dataclass
class ExperimentResult:
    runs: pd.DataFrame = field(default_factory=pd.DataFrame)
    predictions: pd.DataFrame = field(default_factory=pd.DataFrame)
    split_stats: pd.DataFrame = field(default_factory=pd.DataFrame)


def precompute(dataset):
    """Featurise once; splits and models reuse the same arrays."""
    X, fps = features.featurise(dataset.smiles)
    groups = {
        "random": None,
        "scaffold": splits.scaffold_groups(dataset.smiles),
        "cluster": splits.butina_groups(fps),
    }
    return X, fps, groups


def run_dataset(
    dataset,
    seeds=DEFAULT_SEEDS,
    split_kinds=splits.SPLIT_NAMES,
    model_names=models.MODEL_NAMES,
    test_fraction: float = splits.DEFAULT_TEST_FRACTION,
    n_jobs: int = -1,
) -> ExperimentResult:
    """Fit every model on every split for every seed; collect everything."""
    X, fps, groups = precompute(dataset)
    y = dataset.y
    n = len(dataset)

    run_rows, pred_frames, stat_rows = [], [], []

    for kind in split_kinds:
        if groups[kind] is not None:
            stats = splits.group_statistics(groups[kind])
            stats.update({"dataset": dataset.name, "split": kind})
            stat_rows.append(stats)

        for seed in seeds:
            train_idx, test_idx = splits.make_split(
                kind, n=n, smiles=dataset.smiles, fingerprints=fps, seed=seed,
                test_fraction=test_fraction, groups=groups[kind],
            )
            train_fps = [fps[i] for i in train_idx]
            test_fps = [fps[i] for i in test_idx]
            similarity = applicability.nearest_training_similarity(test_fps, train_fps)

            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]

            for model_name in model_names:
                model = models.build_model(model_name, seed=seed, n_jobs=n_jobs)
                t0 = time.perf_counter()
                model.fit(X_train, y_train)
                fit_seconds = time.perf_counter() - t0
                y_pred = model.predict(X_test)

                run_rows.append(
                    {
                        "dataset": dataset.name,
                        "split": kind,
                        "model": model_name,
                        "seed": seed,
                        "n_train": len(train_idx),
                        "n_test": len(test_idx),
                        "rmse": rmse(y_test, y_pred),
                        "mae": mae(y_test, y_pred),
                        "r2": r2(y_test, y_pred),
                        "mean_nn_similarity": float(similarity.mean()),
                        "median_nn_similarity": float(np.median(similarity)),
                        "fit_seconds": fit_seconds,
                        **models.chosen_hyperparameters(model_name, model),
                    }
                )
                pred_frames.append(
                    pd.DataFrame(
                        {
                            "dataset": dataset.name,
                            "split": kind,
                            "model": model_name,
                            "seed": seed,
                            "smiles": dataset.smiles[test_idx],
                            "similarity": similarity,
                            "y_true": y_test,
                            "y_pred": y_pred,
                        }
                    )
                )
                log.info(
                    "%s | %s | %s | seed %d -> RMSE %.3f (%.1fs)",
                    dataset.name, kind, model_name, seed,
                    run_rows[-1]["rmse"], fit_seconds,
                )

    return ExperimentResult(
        runs=pd.DataFrame(run_rows),
        predictions=pd.concat(pred_frames, ignore_index=True),
        split_stats=pd.DataFrame(stat_rows),
    )


def summarise(runs: pd.DataFrame) -> pd.DataFrame:
    """Mean and standard deviation of each metric over seeds."""
    grouped = runs.groupby(["dataset", "split", "model"], sort=False)
    out = grouped.agg(
        rmse_mean=("rmse", "mean"),
        rmse_std=("rmse", "std"),
        mae_mean=("mae", "mean"),
        mae_std=("mae", "std"),
        r2_mean=("r2", "mean"),
        r2_std=("r2", "std"),
        mean_nn_similarity=("mean_nn_similarity", "mean"),
        n_seeds=("seed", "count"),
        n_test_mean=("n_test", "mean"),
    ).reset_index()
    return out


def degradation(summary: pd.DataFrame, reference: str = "random") -> pd.DataFrame:
    """Percentage change in mean RMSE from the reference split, per model."""
    base = (
        summary[summary["split"] == reference]
        .set_index(["dataset", "model"])["rmse_mean"]
        .rename("rmse_reference")
    )
    out = summary.join(base, on=["dataset", "model"])
    out["rmse_change_pct"] = 100.0 * (out["rmse_mean"] / out["rmse_reference"] - 1.0)
    return out
