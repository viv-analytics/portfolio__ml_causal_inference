"""
Project-wide constants for the 401(k) causal inference analysis.

Centralising magic numbers here prevents drift between notebooks and
makes sensitivity analyses ("what if we use a different threshold?")
straightforward to run.
"""

# ── Reproducibility ────────────────────────────────────────────────────────────

DEFAULT_RANDOM_STATE: int = 42
"""Shared random seed used across all models and cross-fitting folds."""

# ── Causal Estimates (consensus from NB 04–05) ────────────────────────────────

CAUSAL_ATE: float = 9_800.0
"""
DML/Causal-Forest consensus ATE estimate (~$9,800).
Used as the reference line in coefficient stability and LATE comparison plots.
Source: Notebooks 04–05 (econml LinearDML + CausalForestDML).
"""

NAIVE_OLS_ATE: float = 19_300.0
"""
Naive OLS estimate with no controls — the biased starting point.
Nearly 2× the causal estimate; gap is pure selection bias.
Source: Notebook 02.
"""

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
