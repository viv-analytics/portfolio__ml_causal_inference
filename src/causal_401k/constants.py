"""
Project-wide constants for the 401(k) causal inference analysis.

Centralising magic numbers here prevents drift between notebooks and
makes sensitivity analyses ("what if we use a different threshold?")
straightforward to run.
"""

# ── Reproducibility ────────────────────────────────────────────────────────────

DEFAULT_RANDOM_STATE: int = 42
"""Shared random seed used across all models and cross-fitting folds."""

# ── Estimates from Notebooks 02–05 ────────────────────────────────────────────

METHOD_RESULTS: dict[str, tuple[float, float, float]] = {
    "Naive OLS (no controls)": (27_372.0, 24_578.0, 30_165.0),   # NB 02
    "OLS with controls":       (11_068.0,  8_455.0, 13_681.0),   # NB 02
    "PSM (1:1 NN)":            (13_179.0,  8_599.0, 17_572.0),   # NB 03 (effect on participants)
    "IPW (stabilized)":        ( 9_432.0,  4_907.0, 13_444.0),   # NB 03
    "AIPW (Doubly Robust)":    (12_283.0,  7_282.0, 17_283.0),   # NB 03
    "Manual DML (Lasso)":      (11_238.0,  7_480.0, 14_996.0),   # NB 04
    "Manual DML (GBM)":        (15_558.0, 12_438.0, 18_678.0),   # NB 04
    "Causal Forest ATE":       (11_247.0, -7_854.0, 30_349.0),   # NB 05
}
"""
Estimate and 95% CI per method: (ate, ci_lower, ci_upper).
Notebooks 01, 05, 06 and 07 read their comparison figures from here.
Update these values when Notebooks 02–05 give new results.
"""

CAUSAL_ATE, CAUSAL_ATE_CI_LOW, CAUSAL_ATE_CI_HIGH = METHOD_RESULTS["Manual DML (Lasso)"]
"""
Reference ATE (~$11,200): cross-fitted double ML with Lasso nuisance models.
Used as the reference line in coefficient stability and LATE comparison plots.
"""

NAIVE_OLS_ATE: float = METHOD_RESULTS["Naive OLS (no controls)"][0]
"""Gap between participants and non-participants, with no controls."""

# ── IV / Instrument Diagnostics ───────────────────────────────────────────────

IV_FIRST_STAGE_F_THRESHOLD: int = 10
"""
Stock & Yogo (2005) rule of thumb: F-statistic below this value indicates
a weak instrument. The 401(k) first-stage F exceeds 12,000 — far above threshold.
"""

# ── Matching / Propensity Score ───────────────────────────────────────────────

PROPENSITY_TRIM_MIN: float = 0.1
PROPENSITY_TRIM_MAX: float = 0.9
"""
Common-support trimming bounds for propensity scores.
Units outside [0.1, 0.9] lack reliable counterfactuals.
"""

SMD_BALANCE_THRESHOLD: float = 0.1
"""
Rule of thumb for covariate balance: |SMD| < 0.1 is considered well-balanced.
Source: Austin (2011), "An Introduction to Propensity Score Methods."
"""

# ── Policy Tree ───────────────────────────────────────────────────────────────

POLICY_TREE_MAX_DEPTH: int = 3
"""
Maximum depth of the policy decision tree in NB 05.
Depth 3 = at most 7 leaf nodes — interpretable for an HR audience.
"""

POLICY_TREE_MIN_SAMPLES_LEAF: int = 100
"""
Minimum observations per leaf in the policy tree.
Prevents overfitting to very small subgroups with unreliable CATE estimates.
"""

# ── ROI Calculation ───────────────────────────────────────────────────────────

COST_PER_ENROLLMENT: float = 200.0
"""
Estimated cost per employee enrollment campaign (HR outreach, materials).
Used in the ROI calculation in NB 05.
Adjust this value to run sensitivity analysis on the business case.
"""
