import numpy as np
import pytest

from causal_401k import heterogeneity as het
from causal_401k import individual as iv


def test_ranking_finds_a_real_difference_and_invents_none():
    rng = np.random.default_rng(1)
    n, halves, flat = 3000, [], []
    for _ in range(5):
        tau = rng.normal(size=n)
        halves.append((np.arange(n), tau, tau + rng.normal(size=n)))
        flat.append((np.arange(n), tau, rng.normal(size=n)))
    assert het.quarters(halves).loc["difference", "low"] > 1
    none = het.quarters(flat).loc["difference"]
    assert none["low"] < 0 < none["high"]


def test_quarters_can_use_another_ranking():
    n = 400
    key = np.arange(n)
    psi = np.where(key >= 300, 5.0, 0.0) + np.random.default_rng(0).normal(scale=0.1, size=n)
    t = het.quarters([(np.arange(n), np.zeros(n), psi)], key=key)
    assert t.loc[1, "value"] == pytest.approx(5, abs=0.1)
    assert t.loc[4, "value"] == pytest.approx(0, abs=0.1)


def test_transformation_is_reversible():
    y = np.array([-500_000.0, -10.0, 0.0, 3_000.0, 1_500_000.0])
    assert np.allclose(iv.unsquash(iv.squash(y)), y)


def test_individual_intervals_cover_the_true_effect():
    """In a simulation both outcomes are known, so the effect itself can be checked."""
    rng = np.random.default_rng(2)
    n = 8000
    x = rng.normal(size=(n, 2))
    d = rng.binomial(1, 1 / (1 + np.exp(-x[:, 0])))
    y0 = 20_000 * x[:, 0] + rng.normal(scale=15_000, size=n)
    y1 = y0 + 10_000 + rng.normal(scale=15_000, size=n)
    y = np.where(d == 1, y1, y0)
    r = iv.individual_intervals(x, y, d, alpha=0.1)
    effect = (y1 - y0)[r["test"]]
    inside = (effect >= r["effect"][:, 0]) & (effect <= r["effect"][:, 1])
    assert inside.mean() >= 0.9
    for share in iv.outcome_coverage(r, y, d).values():
        assert share == pytest.approx(0.9, abs=0.03)
