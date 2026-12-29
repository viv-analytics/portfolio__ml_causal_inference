"""
causal_401k — Causal inference methods applied to the 401(k) savings dataset.

Notebooks:
  01 — Problem framing and data exploration
  02 — Naive regression and its pitfalls
  03 — Matching and IPW
  04 — Double Machine Learning
  05 — Causal Forests and HTE
  06 — Sensitivity analysis (DoWhy, E-values)
  07 — IV/2SLS natural experiment
"""

from causal_401k import plots
from causal_401k.constants import (
    CAUSAL_ATE,
    CAUSAL_ATE_CI_HIGH,
    CAUSAL_ATE_CI_LOW,
    COST_PER_ENROLLMENT,
    DEFAULT_RANDOM_STATE,
    IV_FIRST_STAGE_F_THRESHOLD,
    METHOD_RESULTS,
    NAIVE_OLS_ATE,
    POLICY_TREE_MAX_DEPTH,
    POLICY_TREE_MIN_SAMPLES_LEAF,
    PROPENSITY_TRIM_MAX,
    PROPENSITY_TRIM_MIN,
    SMD_BALANCE_THRESHOLD,
)
from causal_401k.data import get_feature_groups, load_401k
from causal_401k.utils import balance_stats, format_results_table

__all__ = [
    # data
    "get_feature_groups",
    "load_401k",
    # utils
    "balance_stats",
    "format_results_table",
    # plots
    "plots",
    # constants
    "CAUSAL_ATE",
    "CAUSAL_ATE_CI_HIGH",
    "CAUSAL_ATE_CI_LOW",
    "COST_PER_ENROLLMENT",
    "DEFAULT_RANDOM_STATE",
    "IV_FIRST_STAGE_F_THRESHOLD",
    "METHOD_RESULTS",
    "NAIVE_OLS_ATE",
    "POLICY_TREE_MAX_DEPTH",
    "POLICY_TREE_MIN_SAMPLES_LEAF",
    "PROPENSITY_TRIM_MAX",
    "PROPENSITY_TRIM_MIN",
    "SMD_BALANCE_THRESHOLD",
]
