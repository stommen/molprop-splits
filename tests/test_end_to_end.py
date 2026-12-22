"""A tiny end-to-end run, so CI catches a broken pipeline, not just a broken
function. Uses 60 real ESOL molecules, two seeds and the two cheap models."""

from __future__ import annotations

import numpy as np

from molprop import evaluate
from molprop.data import Dataset, load_dataset


def _small_dataset() -> Dataset:
    full = load_dataset("esol")
    rng = np.random.default_rng(0)
    idx = rng.choice(len(full), size=60, replace=False)
    return Dataset(
        name="esol_small",
        smiles=full.smiles[idx],
        y=full.y[idx],
        label=full.label,
        unit=full.unit,
        report={},
    )


def test_end_to_end_matrix_runs_and_summarises():
    dataset = _small_dataset()
    result = evaluate.run_dataset(
        dataset, seeds=(0, 1), model_names=("mean", "ridge"), test_fraction=0.25
    )
    assert len(result.runs) == 3 * 2 * 2  # splits x seeds x models
    assert result.runs["rmse"].notna().all()
    assert (result.runs["n_train"] + result.runs["n_test"] == len(dataset)).all()

    summary = evaluate.degradation(evaluate.summarise(result.runs))
    assert len(summary) == 3 * 2
    random_rows = summary[summary["split"] == "random"]
    assert np.allclose(random_rows["rmse_change_pct"], 0.0)
    assert summary["rmse_std"].notna().all()


def test_predictions_cover_every_test_molecule_exactly_once_per_run():
    dataset = _small_dataset()
    result = evaluate.run_dataset(
        dataset, seeds=(0,), model_names=("mean",), test_fraction=0.25
    )
    counts = result.predictions.groupby(["split", "model", "seed"]).size()
    expected = result.runs.set_index(["split", "model", "seed"])["n_test"]
    assert (counts.sort_index() == expected.sort_index()).all()


def test_no_test_molecule_appears_in_its_own_training_set():
    """The leak test: for a grouped split, re-derive the training SMILES and
    check the intersection is empty."""
    from molprop import features, splits

    dataset = _small_dataset()
    _, fps = features.featurise(dataset.smiles)
    for kind in ("random", "scaffold", "cluster"):
        train, test = splits.make_split(
            kind, n=len(dataset), smiles=dataset.smiles, fingerprints=fps,
            seed=0, test_fraction=0.25,
        )
        assert set(dataset.smiles[train]).isdisjoint(dataset.smiles[test])
