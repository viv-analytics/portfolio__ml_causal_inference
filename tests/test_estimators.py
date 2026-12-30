import doubleml as dml
import pytest

from causal_401k import estimators as es


@pytest.fixture(scope="module")
def fits(sim):
    df, _ = sim
    X = df[["income", "age"]]
    return X, {t: es.cross_fit(X, df["wealth"], df[t], "Splines", repeats=2, n_jobs=1) for t in ("offer", "joins")}


def test_offer_effect_beats_the_raw_gap(sim, fits):
    df, truth = sim
    r = es.average_effect(df["wealth"], df["offer"], fits[1]["offer"])
    assert r["low"] < truth["offer"] < r["high"]
    assert es.raw_gap(df["wealth"], df["offer"])["low"] > r["high"]


def test_instrument_removes_the_hidden_motive(sim, fits):
    df, truth = sim
    X, nu = fits
    join = es.cross_fit(X, df["joins"], df["offer"], "Splines", repeats=2, n_jobs=1)
    args = df["wealth"], df["joins"], df["offer"], nu["offer"], join
    joiners, participants = es.effect_by_instrument(*args), es.effect_by_instrument(*args, participants=True)
    assert joiners["low"] < truth["joiners"] < joiners["high"]
    assert participants["low"] < truth["participants"] < participants["high"]
    assert es.effect_on_treated(df["wealth"], df["joins"], nu["joins"])["low"] > participants["high"]


def test_agrees_with_doubleml(sim, fits):
    df, _ = sim
    outcome, probability = es.learners("Splines")
    data = dml.DoubleMLData(df, "wealth", "offer", ["income", "age"])
    for score, own in (("ATE", es.average_effect), ("ATTE", es.effect_on_treated)):
        other = dml.DoubleMLIRM(data, outcome, probability, score=score, n_rep=2).fit()
        r = own(df["wealth"], df["offer"], fits[1]["offer"])
        assert r["value"] == pytest.approx(other.coef[0], abs=0.35 * r["se"])
        assert r["se"] == pytest.approx(other.se[0], rel=0.05)


def test_weights_balance_the_groups(sim, fits):
    df, _ = sim
    X, nu = fits
    before = es.smd(X, df["offer"])
    after = es.smd(X, df["offer"], es.overlap_weights(df["offer"], nu["offer"].e[0]))
    assert before["income"] > 0.5
    assert after.abs().max() < 0.1


def test_nobody_joins_without_an_offer_is_handled(sim, fits):
    df, _ = sim
    nu = es.cross_fit(fits[0], df["joins"], df["offer"], "Splines", repeats=1, n_jobs=1)
    assert (nu.mu0 == 0).all()
