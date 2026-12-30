"""Prediction intervals for the effect on a single household (Lei and Candès 2021, package `pyconformal`)."""

import numpy as np
from pyconformal import ConformalITE
from sklearn.model_selection import train_test_split

from causal_401k.estimators import SEED, learners

SCALE = 10_000  # dollars; the transformation is about linear below and logarithmic above


def squash(y):
    return np.arcsinh(np.asarray(y, float) / SCALE)


def unsquash(v):
    return np.sinh(v) * SCALE


def individual_intervals(X, y, d, alpha=0.1, transform=True, seed=SEED) -> dict:
    """Fit on one half, calibrate on a quarter, predict for the last quarter.

    The transformation lets an interval grow with the wealth of the household. It is monotone, so
    the coverage of the two outcome intervals carries over to dollars, and to their difference.
    """
    X, y, d = np.asarray(X, float), np.asarray(y, float), np.asarray(d, int)
    v = squash(y) if transform else y
    fit, rest = train_test_split(np.arange(len(y)), test_size=0.5, stratify=d, random_state=seed)
    cal, test = train_test_split(rest, test_size=0.5, stratify=d[rest], random_state=seed)
    mu, e = {}, None
    for arm in (0, 1):
        model = learners("Boosted trees")[0]
        mu[arm] = model.fit(X[fit][d[fit] == arm], v[fit][d[fit] == arm]).predict(X)
    e = np.clip(learners("Boosted trees")[1].fit(X[fit], d[fit]).predict_proba(X)[:, 1], 0.02, 0.98)

    conformal = ConformalITE(alpha=alpha)
    conformal.calibrate(y=v[cal], treatment=d[cal], mu0_pred=mu[0][cal], mu1_pred=mu[1][cal], propensity=e[cal])
    back = unsquash if transform else (lambda a: a)
    arm_interval = lambda arm, a: back(conformal.predict_counterfactual(  # noqa: E731
        mu_pred=mu[arm][test], propensity=e[test], arm=arm, alpha=a))
    one, zero = arm_interval(1, alpha / 2), arm_interval(0, alpha / 2)
    return {
        "test": test,
        "effect": np.column_stack([one[:, 0] - zero[:, 1], one[:, 1] - zero[:, 0]]),
        "outcome": {arm: arm_interval(arm, alpha) for arm in (0, 1)},
        "propensity": e[test],
    }


def outcome_coverage(result: dict, y, d) -> dict:
    """Share of observed outcomes inside their interval, weighted to all households.

    Only one of the two outcomes of a household is ever observed, so the coverage of the effect
    itself cannot be tested on real data. The coverage of its two parts can.
    """
    y, d = np.asarray(y, float)[result["test"]], np.asarray(d, int)[result["test"]]
    out = {}
    for arm, box in result["outcome"].items():
        inside = (y >= box[:, 0]) & (y <= box[:, 1])
        p = result["propensity"] if arm else 1 - result["propensity"]
        out[arm] = np.average(inside[d == arm], weights=1 / p[d == arm])
    return out
