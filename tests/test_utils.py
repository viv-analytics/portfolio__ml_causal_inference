"""Tests for causal_401k.utils — balance stats and DML helpers."""

import io

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

from causal_401k.utils import (
    balance_stats,
    compute_evalue,
    cross_fit_residuals,
    first_stage_stats,
    format_results_table,
)

# ── Fixtures ───────────────────────────────────────────────────────────────────

@pytest.fixture()
def balanced_df() -> pd.DataFrame:
    """Two perfectly balanced groups (same mean/var for all covariates)."""
    rng = np.random.default_rng(0)
    n = 200
    x1 = rng.standard_normal(n)
    x2 = rng.standard_normal(n)
    treatment = np.repeat([0, 1], n // 2)
    return pd.DataFrame({"x1": x1, "x2": x2, "t": treatment})


@pytest.fixture()
def imbalanced_df() -> pd.DataFrame:
    """Treated group has higher x1 on average — clear imbalance."""
    rng = np.random.default_rng(1)
    n_per = 100
    df = pd.DataFrame({
        "x1": np.concatenate([rng.standard_normal(n_per), rng.standard_normal(n_per) + 2.0]),
        "x2": np.concatenate([rng.standard_normal(n_per), rng.standard_normal(n_per)]),
        "t":  np.repeat([0, 1], n_per),
    })
    return df


# ── balance_stats ──────────────────────────────────────────────────────────────

class TestBalanceStats:
    def test_returns_series(self, balanced_df):
        result = balance_stats(balanced_df, ["x1", "x2"], "t")
        assert isinstance(result, pd.Series)

    def test_index_matches_covariates(self, balanced_df):
        result = balance_stats(balanced_df, ["x1", "x2"], "t")
        assert list(result.index) == ["x1", "x2"]

    def test_nonnegative(self, imbalanced_df):
        result = balance_stats(imbalanced_df, ["x1", "x2"], "t")
        assert (result >= 0).all()

    def test_imbalanced_col_has_large_smd(self, imbalanced_df):
        result = balance_stats(imbalanced_df, ["x1", "x2"], "t")
        # x1 has a 2-unit mean shift; x2 is balanced
        assert result["x1"] > 1.0, "x1 SMD should be large (≈2.0)"
        assert result["x2"] < 0.5, "x2 SMD should be small"

    def test_perfectly_balanced_is_near_zero(self):
        """Same distribution → SMD ≈ 0."""
        rng = np.random.default_rng(42)
        n = 500
        df = pd.DataFrame({
            "x": np.concatenate([rng.standard_normal(n), rng.standard_normal(n)]),
            "t": np.repeat([0, 1], n),
        })
        result = balance_stats(df, ["x"], "t")
        assert result["x"] < 0.2, f"Balanced SMD should be near 0, got {result['x']:.3f}"

    def test_weighted_reduces_imbalance(self, imbalanced_df):
        """IPW weights should reduce (not worsen) imbalance."""
        # Trivial weights: upweight control to match treated mean on x1
        weights = np.ones(len(imbalanced_df))
        # Assign higher weight to control obs with high x1
        control_mask = imbalanced_df["t"] == 0
        weights[control_mask] = np.exp(imbalanced_df.loc[control_mask, "x1"])
        weights /= weights.sum() / len(weights)  # normalize

        smd_before = balance_stats(imbalanced_df, ["x1"], "t")
        smd_after  = balance_stats(imbalanced_df, ["x1"], "t", weights=weights)
        assert smd_after["x1"] < smd_before["x1"], "Weighting should reduce SMD"

    def test_single_covariate(self, balanced_df):
        result = balance_stats(balanced_df, ["x1"], "t")
        assert len(result) == 1
        assert "x1" in result.index


# ── cross_fit_residuals ────────────────────────────────────────────────────────

class TestCrossFitResiduals:
    @pytest.fixture()
    def linear_data(self):
        """Y = 3*T + X + noise, X independent of T — true ATE = 3."""
        rng = np.random.default_rng(7)
        n = 500
        X = rng.standard_normal((n, 3))
        T = (rng.standard_normal(n) > 0).astype(float)
        Y = 3.0 * T + X[:, 0] + 0.5 * rng.standard_normal(n)
        return X, Y, T

    def test_output_shapes(self, linear_data):
        X, Y, T = linear_data
        Y_r, T_r = cross_fit_residuals(X, Y, T, LinearRegression(), LinearRegression(), n_splits=3)
        assert Y_r.shape == Y.shape
        assert T_r.shape == T.shape

    def test_residuals_near_zero_mean(self, linear_data):
        """Cross-fitted residuals should be approximately mean-zero."""
        X, Y, T = linear_data
        Y_r, T_r = cross_fit_residuals(X, Y, T, LinearRegression(), LinearRegression(), n_splits=3)
        assert abs(Y_r.mean()) < 1.0, f"Y residuals mean too large: {Y_r.mean():.3f}"
        assert abs(T_r.mean()) < 0.1, f"T residuals mean too large: {T_r.mean():.3f}"

    def test_ate_recovery_with_linear_models(self, linear_data):
        """DML with linear nuisance on linear DGP should recover ATE ≈ 3."""
        import statsmodels.api as sm

        X, Y, T = linear_data
        Y_r, T_r = cross_fit_residuals(X, Y, T, LinearRegression(), LinearRegression(), n_splits=5)
        model = sm.OLS(Y_r, sm.add_constant(T_r)).fit()
        ate = model.params[1]
        assert abs(ate - 3.0) < 0.4, f"DML ATE {ate:.2f} too far from true 3.0"

    def test_classifier_uses_predict_proba(self, linear_data):
        """When model_t has predict_proba, treatment residuals should be in (-1, 1)."""
        X, Y, T = linear_data
        T_binary = (T > 0).astype(float)
        _y_r, T_r = cross_fit_residuals(
            X, Y, T_binary,
            LinearRegression(),
            LogisticRegression(max_iter=500),
            n_splits=3,
        )
        # predict_proba outputs are in [0,1], so T - P(T=1|X) ∈ (-1, 1)
        assert T_r.min() > -1.0
        assert T_r.max() < 1.0

    def test_random_state_reproducibility(self, linear_data):
        X, Y, T = linear_data
        Y_r1, T_r1 = cross_fit_residuals(X, Y, T, LinearRegression(), LinearRegression(),
                                          n_splits=3, random_state=0)
        Y_r2, T_r2 = cross_fit_residuals(X, Y, T, LinearRegression(), LinearRegression(),
                                          n_splits=3, random_state=0)
        np.testing.assert_array_equal(Y_r1, Y_r2)
        np.testing.assert_array_equal(T_r1, T_r2)

    def test_different_random_states_differ(self, linear_data):
        X, Y, T = linear_data
        Y_r1, _ = cross_fit_residuals(X, Y, T, LinearRegression(), LinearRegression(),
                                       n_splits=3, random_state=0)
        Y_r2, _ = cross_fit_residuals(X, Y, T, LinearRegression(), LinearRegression(),
                                       n_splits=3, random_state=999)
        assert not np.array_equal(Y_r1, Y_r2)


# ── compute_evalue ─────────────────────────────────────────────────────────────

class TestComputeEvalue:
    def test_returns_dict_with_expected_keys(self):
        result = compute_evalue(ate=9_800, ci_lower=7_500, sd_outcome=63_000)
        assert set(result.keys()) == {"evalue_estimate", "evalue_ci", "d_estimate", "rr_estimate"}

    def test_evalue_above_one(self):
        """E-values are always ≥ 1 by definition."""
        result = compute_evalue(ate=9_800, ci_lower=7_500, sd_outcome=63_000)
        assert result["evalue_estimate"] >= 1.0
        assert result["evalue_ci"] >= 1.0

    def test_evalue_estimate_exceeds_ci(self):
        """E-value for the point estimate ≥ E-value for the lower CI bound."""
        result = compute_evalue(ate=9_800, ci_lower=7_500, sd_outcome=63_000)
        assert result["evalue_estimate"] >= result["evalue_ci"]

    def test_zero_ate_gives_evalue_one(self):
        """An ATE of zero implies no effect — E-value should be 1 (no confounder needed)."""
        result = compute_evalue(ate=0, ci_lower=0, sd_outcome=30_000)
        assert abs(result["evalue_estimate"] - 1.0) < 0.01

    def test_ci_at_zero_gives_evalue_one(self):
        """When CI lower bound is zero, E-value for CI should be 1."""
        result = compute_evalue(ate=9_800, ci_lower=0, sd_outcome=63_000)
        assert result["evalue_ci"] == 1.0

    def test_larger_ate_gives_larger_evalue(self):
        """Bigger effect → harder to explain away → higher E-value."""
        r_small = compute_evalue(ate= 5_000, ci_lower=2_000, sd_outcome=63_000)
        r_large = compute_evalue(ate=15_000, ci_lower=2_000, sd_outcome=63_000)
        assert r_large["evalue_estimate"] > r_small["evalue_estimate"]

    def test_cohen_d_formula(self):
        """Cohen's d = ATE / SD_outcome."""
        result = compute_evalue(ate=10_000, ci_lower=5_000, sd_outcome=20_000)
        assert abs(result["d_estimate"] - 0.5) < 1e-9

    def test_rr_monotone_in_d(self):
        """Larger d → larger RR."""
        r1 = compute_evalue(ate=5_000, ci_lower=0, sd_outcome=30_000)
        r2 = compute_evalue(ate=9_000, ci_lower=0, sd_outcome=30_000)
        assert r2["rr_estimate"] > r1["rr_estimate"]


# ── first_stage_stats ──────────────────────────────────────────────────────────

class TestFirstStageStats:
    @pytest.fixture()
    def iv_data(self):
        """Simple IV DGP: Z strongly predicts T; T causes Y."""
        rng = np.random.default_rng(42)
        n = 500
        Z = rng.integers(0, 2, n).astype(float)
        X = pd.DataFrame({
            "x1": rng.standard_normal(n),
            "x2": rng.standard_normal(n),
        })
        # Strong first stage: Z explains most of T
        T = (0.7 * Z + 0.2 * X["x1"] + 0.3 * rng.standard_normal(n) > 0.5).astype(float)
        return Z, T, X

    def test_returns_dict_with_expected_keys(self, iv_data):
        Z, T, X = iv_data
        result = first_stage_stats(Z, T, X)
        assert set(result.keys()) == {
            "compliance_rate", "partial_F", "partial_r2", "r2_full", "r2_controls"
        }

    def test_compliance_rate_is_positive(self, iv_data):
        """Z increases T → compliance rate (coef on Z) should be positive."""
        Z, T, X = iv_data
        result = first_stage_stats(Z, T, X)
        assert result["compliance_rate"] > 0.0

    def test_compliance_rate_between_zero_and_one(self, iv_data):
        """For binary T, compliance rate is a fraction, so in (0, 1)."""
        Z, T, X = iv_data
        result = first_stage_stats(Z, T, X)
        assert 0.0 < result["compliance_rate"] < 1.0

    def test_strong_instrument_large_f(self, iv_data):
        """A strong instrument should produce F >> 10."""
        Z, T, X = iv_data
        result = first_stage_stats(Z, T, X)
        assert result["partial_F"] > 10.0

    def test_r2_full_exceeds_r2_controls(self, iv_data):
        """Adding Z to controls should (weakly) increase R²."""
        Z, T, X = iv_data
        result = first_stage_stats(Z, T, X)
        assert result["r2_full"] >= result["r2_controls"]

    def test_partial_r2_between_zero_and_one(self, iv_data):
        Z, T, X = iv_data
        result = first_stage_stats(Z, T, X)
        assert 0.0 <= result["partial_r2"] <= 1.0

    def test_weak_instrument_small_f(self):
        """A random Z unrelated to T should produce a small F-stat."""
        rng = np.random.default_rng(99)
        n = 500
        Z = rng.integers(0, 2, n).astype(float)   # random, not predictive
        T = rng.integers(0, 2, n).astype(float)   # independent of Z
        X = pd.DataFrame({"x1": rng.standard_normal(n)})
        result = first_stage_stats(Z, T, X)
        # Weak instrument — F should be < 10 most of the time
        assert result["partial_F"] < 50.0   # generous bound; usually ~0–4

    def test_accepts_series_inputs(self, iv_data):
        """Z and T can be pd.Series (not just numpy arrays)."""
        Z_arr, T_arr, X = iv_data
        Z_ser = pd.Series(Z_arr)
        T_ser = pd.Series(T_arr)
        result = first_stage_stats(Z_ser, T_ser, X)
        assert isinstance(result, dict)


# ── format_results_table ───────────────────────────────────────────────────────

class TestFormatResultsTable:
    @pytest.fixture()
    def results(self):
        return {
            "Naive OLS (no controls)": (19_000, 18_000, 20_000),
            "Manual DML (GBM)":        ( 9_800,  8_000, 11_600),
        }

    def test_runs_without_error(self, results, capsys):
        """format_results_table should print without raising."""
        format_results_table(results)
        # rich prints to stdout/stderr — just check no exception raised

    def test_custom_title_runs(self, results):
        format_results_table(results, title="Custom Title")

    def test_empty_results_runs(self):
        """Empty dict should render an empty table, not crash."""
        format_results_table({})

    def test_single_row(self):
        format_results_table({"Only Method": (5_000, 3_000, 7_000)})

    def test_known_method_note_applied(self, results, capsys):
        """Methods in _METHOD_NOTES should get a note appended — no KeyError."""
        # Specifically check that the known method names don't raise
        known_methods = {
            "Naive OLS (no controls)":  (19_000, 18_000, 20_000),
            "OLS with controls":        (12_000, 10_000, 14_000),
            "econml LinearDML":         ( 9_800,  8_000, 11_600),
            "Causal Forest ATE":        ( 9_400,  8_100, 10_700),
            "IV/2SLS (LATE)":           ( 7_327,  2_773, 11_881),
        }
        format_results_table(known_methods)   # should not raise KeyError
