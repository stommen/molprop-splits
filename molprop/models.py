"""The four regressors compared in this project.

Deliberately shallow: the subject of the project is the split, not the model,
so every model has fixed, documented settings and nothing is tuned per split.
Tuning per split would confound the comparison -- a harder split would then
differ both in difficulty and in how much search was spent on it.

* ``mean`` -- predict the training mean for everything. The floor. Any model
  that fails to beat it on a split has learned nothing transferable on that
  split, and it is worth knowing which splits push models towards it.
* ``ridge`` -- linear ridge regression on scaled features. The alpha is chosen
  by leave-one-out cross-validation *inside the training set only*, over a
  fixed logarithmic grid (scikit-learn's ``RidgeCV`` does this in closed form
  from one SVD, so it costs about as much as a single fit), so no test
  information leaks.
* ``random_forest`` -- 500 trees, ``max_features="sqrt"``.
* ``gradient_boosting`` -- scikit-learn's ``HistGradientBoostingRegressor``,
  500 iterations with early stopping on an internal validation fraction.

The fingerprint block is binary and the descriptor block is not, so ridge gets
a ``StandardScaler``; the tree models are scale-invariant and do not.
"""

from __future__ import annotations

import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RIDGE_ALPHAS = np.logspace(-2, 4, 25)

MODEL_NAMES = ("mean", "ridge", "random_forest", "gradient_boosting")

PRETTY_MODEL_NAMES = {
    "mean": "Train-mean baseline",
    "ridge": "Ridge regression",
    "random_forest": "Random forest",
    "gradient_boosting": "Gradient boosting",
}


def build_model(name: str, seed: int = 0, n_jobs: int = -1):
    """Return an unfitted scikit-learn estimator for ``name``."""
    if name == "mean":
        return DummyRegressor(strategy="mean")
    if name == "ridge":
        return Pipeline(
            [
                ("scale", StandardScaler(with_mean=True)),
                ("ridge", RidgeCV(alphas=RIDGE_ALPHAS)),
            ]
        )
    if name == "random_forest":
        return RandomForestRegressor(
            n_estimators=500,
            max_features="sqrt",
            min_samples_leaf=1,
            random_state=seed,
            n_jobs=n_jobs,
        )
    if name == "gradient_boosting":
        return HistGradientBoostingRegressor(
            max_iter=500,
            learning_rate=0.05,
            max_leaf_nodes=31,
            l2_regularization=1.0,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=25,
            random_state=seed,
        )
    raise KeyError(f"unknown model {name!r}; choose from {MODEL_NAMES}")


def chosen_hyperparameters(name: str, fitted) -> dict:
    """Whatever the fit chose for itself, for the record."""
    if name == "ridge":
        return {"alpha": float(fitted.named_steps["ridge"].alpha_)}
    if name == "gradient_boosting":
        return {"n_iter": int(fitted.n_iter_)}
    return {}
