"""Doubly robust estimates with repeated cross-fitting.

One set of nuisance predictions serves every estimand, so differences between the rows of the
results table come from the question and not from the model.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, LogisticRegression, RidgeCV
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

SEED = 42
Z95 = 1.959964


def _splines():
    return make_pipeline(SplineTransformer(n_knots=5, degree=3, knots="quantile", extrapolation="constant"),
                         StandardScaler())


def learners(name: str):
    """Outcome model and probability model."""
    if name == "Linear":
        return LinearRegression(), make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    if name == "Splines":
        return (make_pipeline(_splines(), RidgeCV(alphas=np.logspace(0, 4, 9))),
                make_pipeline(_splines(), LogisticRegression(C=0.05, max_iter=2000)))
    if name == "Random forest":
        kw = dict(n_estimators=300, min_samples_leaf=20, max_features=0.5, random_state=SEED)
        return RandomForestRegressor(**kw), RandomForestClassifier(**kw)
    if name == "Boosted trees":
        kw = dict(learning_rate=0.05, max_leaf_nodes=8, min_samples_leaf=40, random_state=SEED)
        return HistGradientBoostingRegressor(max_iter=150, **kw), HistGradientBoostingClassifier(max_iter=100, **kw)
    raise ValueError(name)


@dataclass
class Nuisance:
    """Out-of-fold predictions, one row per repetition of the sample split."""

    mu0: np.ndarray
    mu1: np.ndarray
    e: np.ndarray


def _one_split(X, y, d, learner, folds, seed, clip):
    outcome, probability = learners(learner)
    mu0, mu1, e = (np.zeros(len(y)) for _ in range(3))
    for tr, te in StratifiedKFold(folds, shuffle=True, random_state=seed).split(X, d):
        for arm, out in ((0, mu0), (1, mu1)):
            keep = tr[d[tr] == arm]
            out[te] = outcome.fit(X[keep], y[keep]).predict(X[te]) if np.ptp(y[keep]) > 0 else y[keep][0]
        e[te] = probability.fit(X[tr], d[tr]).predict_proba(X[te])[:, 1]
    return mu0, mu1, np.clip(e, clip, 1 - clip)


def cross_fit(X, y, d, learner="Boosted trees", repeats=5, folds=5, clip=0.01, n_jobs=-1) -> Nuisance:
    """Predict both outcomes and the probability of treatment for households that the models have not seen."""
    X, y, d = np.asarray(X, float), np.asarray(y, float), np.asarray(d, int)
    parts = Parallel(n_jobs=n_jobs)(delayed(_one_split)(X, y, d, learner, folds, SEED + r, clip) for r in range(repeats))
    return Nuisance(*(np.stack(p) for p in zip(*parts)))


def dr_scores(y, d, nu: Nuisance) -> np.ndarray:
    """Doubly robust score of the average effect (AIPW), repetitions × households."""
    y, d = np.asarray(y, float), np.asarray(d, float)
    return nu.mu1 - nu.mu0 + d * (y - nu.mu1) / nu.e - (1 - d) * (y - nu.mu0) / (1 - nu.e)


def _aggregate(theta: np.ndarray, se: np.ndarray) -> dict:
    """Median over repetitions. The standard error also carries the spread between sample splits."""
    value = np.median(theta)
    error = np.sqrt(np.median(se**2 + (theta - value) ** 2))
    return {"value": value, "low": value - Z95 * error, "high": value + Z95 * error, "se": error}


def average_effect(y, d, nu: Nuisance) -> dict:
    psi = dr_scores(y, d, nu)
    return _aggregate(psi.mean(1), psi.std(1, ddof=1) / np.sqrt(psi.shape[1]))


def _treated_scores(y, d, nu: Nuisance) -> np.ndarray:
    y, d = np.asarray(y, float), np.asarray(d, float)
    return (d - (1 - d) * nu.e / (1 - nu.e)) * (y - nu.mu0) / d.mean()


def effect_on_treated(y, d, nu: Nuisance) -> dict:
    psi = _treated_scores(y, d, nu)
    d = np.asarray(d, float)
    theta = psi.mean(1)
    influence = psi - theta[:, None] * d / d.mean()
    return _aggregate(theta, influence.std(1, ddof=1) / np.sqrt(len(d)))


def effect_by_instrument(y, d, z, nu_y: Nuisance, nu_d: Nuisance, participants: bool = False) -> dict:
    """Effect of participation, identified by the offer.

    By default it averages over all households that would join if they got an offer (LATE).
    With `participants=True` it averages over those that got the offer and joined. The two
    differ if the offer goes to households with a larger effect. Nobody joins without an
    offer, so the second one is the effect on participants.
    """
    scores = _treated_scores if participants else dr_scores
    top, bottom = scores(y, z, nu_y), scores(d, z, nu_d)
    theta = top.mean(1) / bottom.mean(1)
    influence = (top - theta[:, None] * bottom) / bottom.mean(1)[:, None]
    return _aggregate(theta, influence.std(1, ddof=1) / np.sqrt(top.shape[1]))


def raw_gap(y, d) -> dict:
    y, d = np.asarray(y, float), np.asarray(d, int)
    a, b = y[d == 1], y[d == 0]
    se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    gap = a.mean() - b.mean()
    return {"value": gap, "low": gap - Z95 * se, "high": gap + Z95 * se, "se": se}


def smd(X: pd.DataFrame, d, weights=None) -> pd.Series:
    """Standardised difference of means. The scale is the unweighted one, so weighting cannot shrink it."""
    d = np.asarray(d, int)
    w = np.ones(len(d)) if weights is None else np.asarray(weights, float)
    mean = lambda arm: X[d == arm].mul(w[d == arm], axis=0).sum() / w[d == arm].sum()  # noqa: E731
    return (mean(1) - mean(0)) / np.sqrt((X[d == 1].var() + X[d == 0].var()) / 2)


def overlap_weights(d, e) -> np.ndarray:
    """Inverse probability weights."""
    return np.where(np.asarray(d) == 1, 1 / e, 1 / (1 - e))
