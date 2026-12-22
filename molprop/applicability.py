"""Domain of applicability: when should you believe the model?

For each test molecule we compute the Tanimoto similarity to its *nearest*
training molecule, on the same Morgan fingerprints the models see. That single
number is a cheap, honest measure of how far outside the training set a
prediction lies. Binning the test set by it and plotting error against the bin
turns the model from a black box into something with an operating range: "below
0.3 similarity, this model is no better than guessing the mean".

This is the cheminformatics version of the "error grows with distance from the
mast" plot in my radio signal-strength project. Both say the same thing: the
average test error is a summary over a mixture of easy and hard cases, and a
project team wants to know which one they are in *before* spending money.

Tanimoto similarity between two binary fingerprints is
``|A and B| / |A or B|`` -- the fraction of the substructures present in either
molecule that are present in both. 1.0 means identical fingerprints (not
necessarily identical molecules), 0.0 means no shared substructure.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from rdkit import DataStructs

#: Bin edges for nearest-neighbour Tanimoto similarity. The lowest bin is the
#: "nothing like it in training" regime; the highest is near-duplicate.
#: The last edge is open-ended so that a similarity of exactly 1.0 -- distinct
#: molecules can share a fingerprint -- lands in the top bin instead of being
#: dropped.
SIMILARITY_BINS = [0.0, 0.3, 0.4, 0.5, 0.6, 0.8, np.inf]
SIMILARITY_BIN_LABELS = [
    "<0.3",
    "0.3-0.4",
    "0.4-0.5",
    "0.5-0.6",
    "0.6-0.8",
    ">0.8",
]


def nearest_training_similarity(test_fps, train_fps) -> np.ndarray:
    """Max Tanimoto similarity from each test molecule to any training molecule."""
    out = np.empty(len(test_fps), dtype=float)
    for i, fp in enumerate(test_fps):
        sims = DataStructs.BulkTanimotoSimilarity(fp, train_fps)
        out[i] = max(sims) if sims else 0.0
    return out


def bin_similarity(similarity: np.ndarray) -> pd.Categorical:
    return pd.cut(
        similarity,
        bins=SIMILARITY_BINS,
        labels=SIMILARITY_BIN_LABELS,
        include_lowest=True,
        right=False,
    )


def error_by_similarity(frame: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-molecule predictions into RMSE per similarity bin.

    ``frame`` needs the columns ``similarity``, ``y_true`` and ``y_pred``.
    Rows from every seed are pooled, so a bin that is empty for one seed still
    gets a number; ``n`` is the pooled count of test molecules.
    """
    work = frame.copy()
    work["bin"] = bin_similarity(work["similarity"].to_numpy())
    work["sq_error"] = (work["y_true"] - work["y_pred"]) ** 2
    grouped = work.groupby("bin", observed=False)
    out = pd.DataFrame(
        {
            "n": grouped.size(),
            "mean_similarity": grouped["similarity"].mean(),
            "rmse": np.sqrt(grouped["sq_error"].mean()),
            "mae": grouped.apply(
                lambda g: float(np.mean(np.abs(g["y_true"] - g["y_pred"]))),
                include_groups=False,
            ),
            "bias": grouped.apply(
                lambda g: float(np.mean(g["y_pred"] - g["y_true"])),
                include_groups=False,
            ),
        }
    )
    return out.reset_index()
