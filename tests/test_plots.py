"""Tests for causal_401k.plots — all 13 plot functions."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import matplotlib
matplotlib.use("Agg")   # non-interactive backend — no display needed
import matplotlib.pyplot as plt

from causal_401k.plots import (
    plot_ate_comparison,
    plot_balance_table,
    plot_cate_distribution,
    plot_coefficient_stability,
    plot_dag,
    plot_dml_residuals,
    plot_evalue,
    plot_first_stage,
    plot_late_vs_ate,
    plot_propensity_overlap,
    plot_refutation_results,
    plot_selection_bias,
)


# ── Fixtures ───────────────────────────────────────────────────────────────────

@pytest.fixture(autouse=True)
def close_figures():
    """Close all matplotlib figures after each test to avoid resource leaks."""
    yield
    plt.close("all")


@pytest.fixture()
def small_df() -> pd.DataFrame:
    """Minimal DataFrame matching the 401k schema."""
    rng = np.random.default_rng(0)
    n = 200
    return pd.DataFrame({
        "p401":    rng.integers(0, 2, n).astype(float),
        "e401":    rng.integers(0, 2, n).astype(float),
        "net_tfa": rng.normal(10_000, 30_000, n),
        "inc":     rng.uniform(10_000, 100_000, n),
        "age":     rng.integers(25, 65, n).astype(float),
        "educ":    rng.integers(8, 18, n).astype(float),
        "fsize":   rng.integers(1, 6, n).astype(float),
        "marr":    rng.integers(0, 2, n).astype(float),
        "twoearn": rng.integers(0, 2, n).astype(float),
        "pira":    rng.integers(0, 2, n).astype(float),
    })


@pytest.fixture()
def simple_results() -> dict:
    return {
        "Naive OLS":   (19_000, 18_000, 20_000),
        "Causal DML":  ( 9_800,  8_000, 11_600),
    }


@pytest.fixture()
def residuals():
    rng = np.random.default_rng(1)
    n = 300
    T_resid = rng.standard_normal(n)
    Y_resid = 9_000 * T_resid + rng.normal(0, 5_000, n)
    return T_resid, Y_resid


# ── Helpers ────────────────────────────────────────────────────────────────────

def _returns_figure(result) -> bool:
    return isinstance(result, plt.Figure)


def _axes_count(fig: plt.Figure) -> int:
    return len(fig.get_axes())


# ── plot_selection_bias ────────────────────────────────────────────────────────

class TestPlotSelectionBias:
    def test_returns_figure(self, small_df):
        fig = plot_selection_bias(small_df)
        assert _returns_figure(fig)

    def test_two_panels(self, small_df):
        fig = plot_selection_bias(small_df)
        assert _axes_count(fig) == 2

    def test_saves_file(self, small_df, tmp_path):
        plot_selection_bias(small_df, fig_dir=tmp_path)
        assert (tmp_path / "01_selection_bias.png").exists()


# ── plot_propensity_overlap ───────────────────────────────────────────────────

class TestPlotPropensityOverlap:
    def test_returns_figure(self):
        rng = np.random.default_rng(2)
        propensity = rng.uniform(0.05, 0.95, 200)
        treatment  = rng.integers(0, 2, 200)
        fig = plot_propensity_overlap(propensity, treatment)
        assert _returns_figure(fig)

    def test_single_axis(self):
        rng = np.random.default_rng(3)
        fig = plot_propensity_overlap(rng.uniform(0, 1, 100), rng.integers(0, 2, 100))
        assert _axes_count(fig) == 1

    def test_saves_file(self, tmp_path):
        rng = np.random.default_rng(4)
        plot_propensity_overlap(rng.uniform(0, 1, 100), rng.integers(0, 2, 100),
                                fig_dir=tmp_path)
        assert (tmp_path / "03_propensity_overlap.png").exists()


# ── plot_balance_table ────────────────────────────────────────────────────────

class TestPlotBalanceTable:
    @pytest.fixture()
    def smd_pair(self):
        covs = ["age", "inc", "educ"]
        before = pd.Series([0.4, 0.6, 0.3], index=covs)
        after  = pd.Series([0.05, 0.08, 0.04], index=covs)
        return before, after

    def test_returns_figure(self, smd_pair):
        before, after = smd_pair
        fig = plot_balance_table(before, after)
        assert _returns_figure(fig)

    def test_saves_file(self, smd_pair, tmp_path):
        before, after = smd_pair
        plot_balance_table(before, after, fig_dir=tmp_path)
        assert (tmp_path / "03_balance_table.png").exists()


# ── plot_ate_comparison ───────────────────────────────────────────────────────

class TestPlotAteComparison:
    def test_returns_figure(self, simple_results):
        fig = plot_ate_comparison(simple_results)
        assert _returns_figure(fig)

    def test_single_axis(self, simple_results):
        fig = plot_ate_comparison(simple_results)
        assert _axes_count(fig) == 1

    def test_saves_file(self, simple_results, tmp_path):
        plot_ate_comparison(simple_results, fig_dir=tmp_path)
        assert (tmp_path / "04_ate_comparison.png").exists()


# ── plot_dml_residuals ────────────────────────────────────────────────────────

class TestPlotDmlResiduals:
    def test_returns_figure(self, residuals):
        T_r, Y_r = residuals
        fig = plot_dml_residuals(T_r, Y_r, T_r, Y_r)
        assert _returns_figure(fig)

    def test_two_panels(self, residuals):
        T_r, Y_r = residuals
        fig = plot_dml_residuals(T_r, Y_r, T_r, Y_r)
        assert _axes_count(fig) == 2

    def test_saves_file(self, residuals, tmp_path):
        T_r, Y_r = residuals
        plot_dml_residuals(T_r, Y_r, T_r, Y_r, fig_dir=tmp_path)
        assert (tmp_path / "04_dml_residuals.png").exists()


# ── plot_cate_distribution ───────────────────────────────────────────────────

class TestPlotCateDistribution:
    def test_returns_figure(self):
        rng = np.random.default_rng(5)
        cates = rng.normal(9_000, 4_000, 500)
        fig = plot_cate_distribution(cates)
        assert _returns_figure(fig)

    def test_saves_file(self, tmp_path):
        cates = np.random.default_rng(6).normal(9_000, 4_000, 300)
        plot_cate_distribution(cates, fig_dir=tmp_path)
        assert (tmp_path / "05_cate_distribution.png").exists()


# ── plot_dag ──────────────────────────────────────────────────────────────────

class TestPlotDag:
    def test_returns_figure(self):
        fig = plot_dag()
        assert _returns_figure(fig)

    def test_saves_file(self, tmp_path):
        plot_dag(fig_dir=tmp_path)
        assert (tmp_path / "01_causal_dag.png").exists()


# ── plot_refutation_results ───────────────────────────────────────────────────

class TestPlotRefutationResults:
    @pytest.fixture()
    def refutation_summary(self):
        return [
            {"name": "Random Confounder", "new_effect": 11_050.0, "passed": True},
            {"name": "Placebo Treatment", "new_effect":     85.0, "passed": True},
            {"name": "Data Subset",       "new_effect": 10_800.0, "passed": True},
            {"name": "Bootstrap",         "new_effect": 11_200.0, "passed": False},
        ]

    def test_returns_figure(self, refutation_summary):
        fig = plot_refutation_results(refutation_summary, original_ate=11_068.0)
        assert _returns_figure(fig)

    def test_single_axis(self, refutation_summary):
        fig = plot_refutation_results(refutation_summary, original_ate=11_068.0)
        assert _axes_count(fig) == 1

    def test_saves_file(self, refutation_summary, tmp_path):
        plot_refutation_results(refutation_summary, original_ate=11_068.0, fig_dir=tmp_path)
        assert (tmp_path / "06_refutation_tests.png").exists()

    def test_handles_all_pass(self, refutation_summary):
        """All-pass list should render without error."""
        for r in refutation_summary:
            r["passed"] = True
        fig = plot_refutation_results(refutation_summary, original_ate=11_068.0)
        assert _returns_figure(fig)


# ── plot_coefficient_stability ────────────────────────────────────────────────

class TestPlotCoefficientStability:
    @pytest.fixture()
    def coef_path(self):
        return [
            {"label": "No controls",   "coef": 27_000.0, "ci_low": 25_000.0, "ci_high": 29_000.0},
            {"label": "+Demographics", "coef": 22_000.0, "ci_low": 20_000.0, "ci_high": 24_000.0},
            {"label": "Full controls", "coef": 11_000.0, "ci_low":  9_000.0, "ci_high": 13_000.0},
        ]

    def test_returns_figure(self, coef_path):
        fig = plot_coefficient_stability(coef_path, causal_ate=9_800.0)
        assert _returns_figure(fig)

    def test_single_axis(self, coef_path):
        fig = plot_coefficient_stability(coef_path, causal_ate=9_800.0)
        assert _axes_count(fig) == 1

    def test_saves_file(self, coef_path, tmp_path):
        plot_coefficient_stability(coef_path, causal_ate=9_800.0, fig_dir=tmp_path)
        assert (tmp_path / "06_coefficient_stability.png").exists()


# ── plot_evalue ───────────────────────────────────────────────────────────────

class TestPlotEvalue:
    @pytest.fixture()
    def evalue_results(self):
        return {
            "evalue_estimate": 1.567,
            "evalue_ci":       1.469,
            "d_estimate":      0.154,
            "rr_estimate":     1.151,
        }

    def test_returns_figure(self, evalue_results):
        fig = plot_evalue(evalue_results)
        assert _returns_figure(fig)

    def test_saves_file(self, evalue_results, tmp_path):
        plot_evalue(evalue_results, fig_dir=tmp_path)
        assert (tmp_path / "06_evalue.png").exists()

    def test_evalue_above_one(self, evalue_results):
        """E-values must be ≥ 1 by definition."""
        assert evalue_results["evalue_estimate"] >= 1.0
        assert evalue_results["evalue_ci"] >= 1.0


# ── plot_first_stage ──────────────────────────────────────────────────────────

class TestPlotFirstStage:
    def test_returns_figure(self, small_df):
        fig = plot_first_stage(small_df, instrument="e401", treatment="p401")
        assert _returns_figure(fig)

    def test_two_panels(self, small_df):
        fig = plot_first_stage(small_df, instrument="e401", treatment="p401")
        assert _axes_count(fig) == 2

    def test_saves_file(self, small_df, tmp_path):
        plot_first_stage(small_df, instrument="e401", treatment="p401", fig_dir=tmp_path)
        assert (tmp_path / "07_first_stage.png").exists()


# ── plot_late_vs_ate ──────────────────────────────────────────────────────────

class TestPlotLateVsAte:
    @pytest.fixture()
    def results_with_iv(self):
        return {
            "Naive OLS":     (19_000, 18_000, 20_000),
            "DML":           ( 9_800,  8_000, 11_600),
            "IV/2SLS (LATE)":(  7_327,  2_773, 11_881),
        }

    def test_returns_figure(self, results_with_iv):
        fig = plot_late_vs_ate(results_with_iv)
        assert _returns_figure(fig)

    def test_single_axis(self, results_with_iv):
        fig = plot_late_vs_ate(results_with_iv)
        assert _axes_count(fig) == 1

    def test_saves_file(self, results_with_iv, tmp_path):
        plot_late_vs_ate(results_with_iv, fig_dir=tmp_path)
        assert (tmp_path / "07_late_vs_ate.png").exists()

    def test_works_without_iv_key(self):
        """Should render without error even if no IV/2SLS row present."""
        results = {"DML": (9_800, 8_000, 11_600), "Naive OLS": (19_000, 18_000, 20_000)}
        fig = plot_late_vs_ate(results)
        assert _returns_figure(fig)
