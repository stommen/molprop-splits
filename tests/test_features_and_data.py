from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from rdkit import DataStructs

from molprop import applicability, data, evaluate, features, models

SMILES = ["CCO", "c1ccccc1", "CC(=O)Oc1ccccc1C(=O)O", "CCCCCCCC"]


def test_featurise_shapes():
    X, fps = features.featurise(SMILES)
    assert X.shape == (len(SMILES), features.FP_BITS + len(features.DESCRIPTOR_NAMES))
    assert len(fps) == len(SMILES)
    assert len(features.feature_names()) == X.shape[1]


def test_fingerprint_block_is_binary():
    X, _ = features.featurise(SMILES)
    fp_block = X[:, : features.FP_BITS]
    assert set(np.unique(fp_block)) <= {0.0, 1.0}


def test_descriptors_are_sane_for_aspirin():
    X, _ = features.featurise(["CC(=O)Oc1ccccc1C(=O)O"])
    desc = dict(zip(features.DESCRIPTOR_NAMES, X[0, features.FP_BITS :]))
    assert 179 < desc["MolWt"] < 181  # aspirin is 180.16 Da
    assert desc["RingCount"] == 1
    assert desc["NumHDonors"] == 1


def test_unparseable_smiles_raises():
    with pytest.raises(ValueError):
        features.featurise(["not_a_molecule"])


def test_canonical_smiles_round_trip():
    assert data.canonical_smiles("C(C)O") == data.canonical_smiles("CCO")
    assert data.canonical_smiles("qqq") is None


def test_clean_frame_averages_duplicates_and_drops_junk():
    frame = pd.DataFrame(
        {
            "smiles": ["CCO", "C(C)O", "c1ccccc1", "nonsense"],
            "y": [1.0, 3.0, 5.0, 7.0],
        }
    )
    cleaned, report = data.clean_frame(frame, "smiles", "y")
    assert report["unparseable_smiles"] == 1
    assert report["duplicate_molecules"] == 1
    assert report["molecules_kept"] == 2
    ethanol = cleaned.loc[cleaned["smiles"] == data.canonical_smiles("CCO"), "y"]
    assert float(ethanol.iloc[0]) == pytest.approx(2.0)


def test_nearest_training_similarity_is_one_for_a_duplicate():
    _, fps = features.featurise(SMILES + ["CCO"])
    sim = applicability.nearest_training_similarity([fps[-1]], fps[:1])
    assert sim[0] == pytest.approx(1.0)


def test_tanimoto_matches_rdkit_for_a_known_pair():
    _, fps = features.featurise(["CCO", "CCCO"])
    assert applicability.nearest_training_similarity([fps[0]], [fps[1]])[
        0
    ] == pytest.approx(DataStructs.TanimotoSimilarity(fps[0], fps[1]))


def test_error_by_similarity_bins_and_scores():
    frame = pd.DataFrame(
        {
            "similarity": [0.1, 0.2, 0.9, 0.95],
            "y_true": [0.0, 0.0, 0.0, 0.0],
            "y_pred": [2.0, 0.0, 1.0, 1.0],
        }
    )
    out = applicability.error_by_similarity(frame).set_index("bin")
    assert out.loc["<0.3", "n"] == 2
    assert out.loc["<0.3", "rmse"] == pytest.approx(np.sqrt(2.0))
    assert out.loc[">0.8", "rmse"] == pytest.approx(1.0)


def test_similarity_of_exactly_one_lands_in_the_top_bin():
    """Distinct molecules can share a Morgan fingerprint, so similarity 1.0
    happens and must not be silently dropped."""
    frame = pd.DataFrame(
        {"similarity": [1.0, 0.85], "y_true": [0.0, 0.0], "y_pred": [1.0, 1.0]}
    )
    out = applicability.error_by_similarity(frame).set_index("bin")
    assert out.loc[">0.8", "n"] == 2
    assert applicability.bin_similarity(np.array([1.0])).isna().sum() == 0


def test_metrics_agree_with_closed_form():
    y = np.array([1.0, 2.0, 3.0])
    p = np.array([1.0, 2.0, 5.0])
    assert evaluate.rmse(y, p) == pytest.approx(np.sqrt(4 / 3))
    assert evaluate.mae(y, p) == pytest.approx(2 / 3)
    assert evaluate.r2(y, y) == pytest.approx(1.0)


def test_mean_baseline_has_r2_near_zero_on_its_own_training_set():
    X = np.random.default_rng(0).normal(size=(50, 3))
    y = np.random.default_rng(1).normal(size=50)
    model = models.build_model("mean")
    model.fit(X, y)
    assert evaluate.r2(y, model.predict(X)) == pytest.approx(0.0, abs=1e-12)


def test_every_model_name_builds_and_fits():
    X = np.random.default_rng(0).normal(size=(60, 5))
    y = X[:, 0] * 2 + np.random.default_rng(1).normal(scale=0.1, size=60)
    for name in models.MODEL_NAMES:
        model = models.build_model(name, seed=0)
        model.fit(X, y)
        assert model.predict(X).shape == (60,)
