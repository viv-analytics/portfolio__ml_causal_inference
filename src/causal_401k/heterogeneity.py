"""Who gains more? Ranking on one half of the sample, evaluation on the other half."""

import numpy as np
import pandas as pd
from econml.dml import CausalForestDML
from joblib import Parallel, delayed
from sklearn.model_selection import train_test_split

from causal_401k.estimators import SEED, Z95, _one_split, learners

QUARTERS = 4


def _one_half(X, y, d, seed):
    a, b = train_test_split(np.arange(len(y)), test_size=0.5, stratify=d, random_state=seed)
    outcome, probability = learners("Boosted trees")
    forest = CausalForestDML(model_y=outcome, model_t=probability, discrete_treatment=True, n_estimators=400,
                             min_samples_leaf=20, cv=3, random_state=seed, n_jobs=1)
    forest.fit(y[a], d[a], X=X[a])
    tau = forest.effect(X[b])
    # Scores of the evaluation half are cross-fitted within that half: the ranking is fixed before.
    mu0, mu1, e = _one_split(X[b], y[b], d[b], "Boosted trees", 5, seed, 0.01)
    psi = mu1 - mu0 + d[b] * (y[b] - mu1) / e - (1 - d[b]) * (y[b] - mu0) / (1 - e)
    return b, tau, psi


def split_scores(X, y, d, splits=21) -> list:
    """Repeat the split: a single one can look good or bad by chance."""
    X, y, d = np.asarray(X, float), np.asarray(y, float), np.asarray(d, int)
    return Parallel(n_jobs=-1)(delayed(_one_half)(X, y, d, SEED + s) for s in range(splits))


def _median(rows: np.ndarray) -> dict:
    """Median estimate and median interval bounds over the splits (Chernozhukov et al. 2018, GenericML).

    Each split has a 95% interval. The median bounds then hold with a confidence of at least 90%.
    """
    value, se = rows[:, 0], rows[:, 1]
    return {"value": np.median(value), "low": np.median(value - Z95 * se), "high": np.median(value + Z95 * se)}


def quarters(halves: list, key=None) -> pd.DataFrame:
    """Average effect by quarter of the ranking, and top minus bottom. `key` ranks by another variable."""
    rows = {k: [] for k in [*range(1, QUARTERS + 1), "difference"]}
    for b, tau, psi in halves:
        rank = tau if key is None else np.asarray(key, float)[b]
        order = np.argsort(np.argsort(-rank, kind="stable"), kind="stable")
        group = order * QUARTERS // len(order) + 1
        stats = {g: (psi[group == g].mean(), psi[group == g].std(ddof=1) / np.sqrt((group == g).sum()))
                 for g in range(1, QUARTERS + 1)}
        for g, s in stats.items():
            rows[g].append(s)
        rows["difference"].append((stats[1][0] - stats[QUARTERS][0], np.hypot(stats[1][1], stats[QUARTERS][1])))
    return pd.DataFrame({k: _median(np.array(v)) for k, v in rows.items()}).T


def profile(halves: list, X: pd.DataFrame) -> pd.DataFrame:
    """Average characteristics of the top and the bottom quarter of the forest ranking."""
    top, bottom = [], []
    for b, tau, _ in halves:
        order = np.argsort(-tau)
        n = len(order) // QUARTERS
        top.append(X.iloc[b[order[:n]]].mean())
        bottom.append(X.iloc[b[order[-n:]]].mean())
    return pd.DataFrame({"top quarter": pd.concat(top, axis=1).mean(1), "bottom quarter": pd.concat(bottom, axis=1).mean(1)})
