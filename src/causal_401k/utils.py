"""
Utility functions: balance statistics, result tables, DML helpers.
"""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import statsmodels.api as sm
from rich.console import Console
from rich.table import Table
from sklearn.model_selection import KFold

# ── Module-level constant: method annotations for the results table ────────────

_METHOD_NOTES: dict[str, str] = {
    "Naive OLS (no controls)":  "Severely upward-biased",
    "OLS with controls":        "Residual confounding likely",
    "PSM (1:1 NN)":             "Requires overlap + correct PS model",
    "IPW (stabilized)":         "Sensitive to extreme weights",
    "AIPW (Doubly Robust)":     "Robust to one misspecification",
    "Manual DML (Lasso)":       "Cross-fitted, semi-parametric",
    "Manual DML (GBM)":         "Flexible nuisance, cross-fitted",
    "econml LinearDML":         "Cross-fitted, semi-parametric",
    "Linear DML (LassoCV)":     "Cross-fitted, semi-parametric",
    "Nonparam DML (GBM)":       "Flexible nuisance, cross-fitted",
    "Causal Forest ATE":        "Aggregated CATE, honest trees",
    "IV/2SLS (LATE)":           "Compliers only; employer eligibility as instrument",
    "DoWhy: Random Confounder":  "Automated refutation — should leave ATE unchanged",
}

# ── Balance Statistics ─────────────────────────────────────────────────────────

def balance_stats(
    df: pd.DataFrame,
    covariates: list[str],
    treatment: str,
    weights: np.ndarray | None = None,
) -> pd.Series:
    """Compute Standardized Mean Difference (SMD) for each covariate.

    SMD = |mean_treated - mean_control| / pooled_std

    Rule of thumb: SMD < 0.1 indicates good balance.

    Parameters
    ----------
    df         : DataFrame containing the data
    covariates : list of covariate column names
    treatment  : name of the binary treatment column (0/1)
    weights    : optional sample weights (e.g. IPW weights for reweighted balance)

    Returns
    -------
    pd.Series with covariate names as index and |SMD| as values
    """
    treated = df[df[treatment] == 1]
    control = df[df[treatment] == 0]

    def _weighted_mean_var(
        series: pd.Series, w: np.ndarray | None
    ) -> tuple[float, float]:
        if w is not None:
            mean = np.average(series, weights=w)
            var  = np.average((series - mean) ** 2, weights=w)
        else:
            mean = series.mean()
            var  = series.var()
        return float(mean), float(var)

    smds: dict[str, float] = {}
    for col in covariates:
        w_t = weights[df[treatment] == 1] if weights is not None else None
        w_c = weights[df[treatment] == 0] if weights is not None else None

        mean_t, var_t = _weighted_mean_var(treated[col], w_t)
        mean_c, var_c = _weighted_mean_var(control[col], w_c)

        pooled_std = np.sqrt((var_t + var_c) / 2)
        smds[col] = abs(mean_t - mean_c) / pooled_std if pooled_std > 0 else 0.0

    return pd.Series(smds, name="SMD")


# ── Results Table ──────────────────────────────────────────────────────────────

def format_results_table(
    results: dict[str, tuple[float, float, float]],
    title: str = "ATE Comparison Across Methods",
) -> None:
    """Print a rich-formatted ATE comparison table.

    Parameters
    ----------
    results : dict mapping method_name → (ate, ci_lower, ci_upper)
    title   : table title
    """
    console = Console()
    table = Table(title=title, show_header=True, header_style="bold cyan")
    table.add_column("Method",  style="bold", min_width=30)
    table.add_column("ATE ($)", justify="right", min_width=12)
    table.add_column("95% CI",  justify="right", min_width=22)
    table.add_column("Notes",   style="dim")

    for method, (ate, ci_lo, ci_hi) in results.items():
        note = _METHOD_NOTES.get(method, "")
        is_naive = "Naive" in method or ("OLS" in method and "DML" not in method)
        style = "dim" if is_naive else ""
        fmt = f"[{style}]{{}}[/{style}]" if style else "{}"
        table.add_row(
            method,
            fmt.format(f"${ate:,.0f}"),
            fmt.format(f"(${ci_lo:,.0f}, ${ci_hi:,.0f})"),
            note,
        )

    console.print(table)


# ── DML Helper ────────────────────────────────────────────────────────────────

def cross_fit_residuals(
    X: np.ndarray,
    Y: np.ndarray,
    T: np.ndarray,
    model_y,
    model_t,
    n_splits: int = 5,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute cross-fitted residuals for the DML Partially Linear Regression.

    The Double ML estimator (Chernozhukov et al. 2018):
      1. Regress Y on X with ML → get residuals Ỹ = Y - Ê[Y|X]
      2. Regress T on X with ML → get residuals T̃ = T - Ê[T|X]
      3. OLS of Ỹ on T̃ → consistent ATE under conditional independence

    Cross-fitting (K-fold sample splitting) prevents regularisation bias:
    each fold's residuals are computed by a model trained on *other* folds.

    Parameters
    ----------
    X            : (n, p) covariate matrix
    Y            : (n,) outcome vector
    T            : (n,) treatment vector — binary (0/1) or continuous
    model_y      : sklearn-compatible regressor for E[Y|X]
    model_t      : sklearn regressor OR classifier for E[T|X].
                   Classifiers (with predict_proba) return P(T=1|X).
    n_splits     : number of cross-fitting folds (5 is standard)
    random_state : random seed for fold reproducibility

    Returns
    -------
    Y_resid : (n,) array — outcome residuals Ỹ
    T_resid : (n,) array — treatment residuals T̃
    """
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    Y_resid = np.zeros(len(Y), dtype=float)
    T_resid = np.zeros(len(T), dtype=float)

    for train_idx, val_idx in kf.split(X):
        X_tr, X_val = X[train_idx], X[val_idx]
        Y_tr, Y_val = Y[train_idx], Y[val_idx]
        T_tr, T_val = T[train_idx], T[val_idx]

        my = copy.deepcopy(model_y)
        mt = copy.deepcopy(model_t)

        my.fit(X_tr, Y_tr)
        mt.fit(X_tr, T_tr)

        Y_resid[val_idx] = Y_val - my.predict(X_val)

        # For classifiers use P(T=1|X); for regressors use the predicted value.
        if hasattr(mt, "predict_proba"):
            t_hat = mt.predict_proba(X_val)[:, 1]
        else:
            t_hat = mt.predict(X_val)

        T_resid[val_idx] = T_val - t_hat

    return Y_resid, T_resid


# ── Sensitivity Analysis Helpers ───────────────────────────────────────────────

def compute_evalue(
    ate: float,
    ci_lower: float,
    sd_outcome: float,
) -> dict[str, float]:
    """Convert an ATE to an E-value for unmeasured confounding sensitivity.

    The E-value answers: "How strong would an unmeasured confounder need to be
    (on the relative-risk scale) to explain away the observed effect?"

    Pipeline:
      1. Standardise ATE to Cohen's d (divide by SD of outcome)
      2. Convert d to approximate RR via exp(0.91 * d)  [Hasselblad & Hedges 1995]
      3. Apply E-value formula: E = RR + sqrt(RR * (RR - 1))

    Parameters
    ----------
    ate        : point estimate of the average treatment effect
    ci_lower   : lower bound of the 95% CI (used to compute E-value for CI)
    sd_outcome : standard deviation of the outcome variable

    Returns
    -------
    dict with keys:
      evalue_estimate : E-value for the point estimate
      evalue_ci       : E-value for the lower confidence bound
      d_estimate      : Cohen's d for the ATE
      rr_estimate     : Approximate relative risk for the ATE
    """
    def _evalue(rr: float) -> float:
        if rr < 1:
            rr = 1 / rr  # work with RR > 1 always
        return rr + np.sqrt(rr * (rr - 1))

    d_est = ate / sd_outcome
    rr_est = np.exp(0.91 * d_est)
    ev_est = _evalue(rr_est)

    d_ci = ci_lower / sd_outcome
    rr_ci = np.exp(0.91 * d_ci)
    ev_ci = _evalue(rr_ci) if ci_lower > 0 else 1.0

    return {
        "evalue_estimate": float(ev_est),
        "evalue_ci":       float(ev_ci),
        "d_estimate":      float(d_est),
        "rr_estimate":     float(rr_est),
    }


def first_stage_stats(
    Z: np.ndarray | pd.Series,
    T: np.ndarray | pd.Series,
    X: pd.DataFrame,
) -> dict[str, float]:
    """Compute first-stage IV diagnostics: compliance rate, partial F-stat, R².

    The first stage regresses the treatment T on the instrument Z and controls X.
    Key outputs:
      - compliance_rate : fraction of the population that complies with the instrument
                          (coefficient on Z in the first-stage regression)
      - partial_F       : F-statistic for Z *after partialling out* X  (t-stat² for Z)
                          Rule of thumb: F > 10 indicates a strong instrument
      - partial_r2      : partial R² for Z after controlling for X
      - r2_full         : R² of the full model (Z + X)
      - r2_controls     : R² of the model with X only (no Z)

    Parameters
    ----------
    Z : (n,) instrument vector
    T : (n,) treatment vector (binary 0/1)
    X : (n, p) DataFrame of control covariates

    Returns
    -------
    dict with keys: compliance_rate, partial_F, partial_r2, r2_full, r2_controls
    """
    Z = np.asarray(Z).ravel()
    T = np.asarray(T).ravel()

    # Full model: T ~ Z + X
    X_full = sm.add_constant(np.column_stack([Z, X.values]))
    res_full = sm.OLS(T, X_full).fit()
    r2_full = float(res_full.rsquared)
    # Coefficient on Z is at index 1 (after the constant)
    compliance_rate = float(res_full.params[1])
    t_stat_z = float(res_full.tvalues[1])
    partial_F = float(t_stat_z ** 2)

    # Controls-only model: T ~ X (no Z)
    X_controls = sm.add_constant(X.values)
    res_controls = sm.OLS(T, X_controls).fit()
    r2_controls = float(res_controls.rsquared)

    # Partial R² = (R²_full - R²_controls) / (1 - R²_controls)
    denom = 1.0 - r2_controls
    partial_r2 = (r2_full - r2_controls) / denom if denom > 0 else 0.0

    return {
        "compliance_rate": compliance_rate,
        "partial_F":       partial_F,
        "partial_r2":      float(partial_r2),
        "r2_full":         r2_full,
        "r2_controls":     r2_controls,
    }
