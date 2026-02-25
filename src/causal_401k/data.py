"""
Data loading and feature definitions for the 401(k) dataset.

Source: Chernozhukov et al. (2018), via doubleml.datasets.fetch_401K()
N = 9,915 observations from the Survey of Income and Program Participation.

Key variables
-------------
net_tfa  : net total financial assets (outcome Y, USD)
p401     : 401k participation (treatment T — endogenous, self-selection)
e401     : 401k eligibility (instrument Z — employer-determined)
age      : age in years
inc      : family income (USD)
fsize    : family size
educ     : years of education
marr     : 1 if married
twoearn  : 1 if two-earner household
pira     : 1 if IRA account holder
"""

from __future__ import annotations

import pandas as pd

# ── Schema ─────────────────────────────────────────────────────────────────────

COLUMN_LABELS: dict[str, str] = {
    "net_tfa": "Net Total Financial Assets ($)",
    "p401":    "401k Participation",
    "e401":    "401k Eligibility",
    "age":     "Age",
    "inc":     "Family Income ($)",
    "fsize":   "Family Size",
    "educ":    "Years of Education",
    "marr":    "Married",
    "twoearn": "Two-Earner Household",
    "pira":    "IRA Account Holder",
}

FEATURE_DESCRIPTIONS: dict[str, str] = {
    "net_tfa": "Net total financial assets in USD — the wealth outcome",
    "p401":    "401(k) participation (endogenous — correlated with unobserved savings propensity)",
    "e401":    "401(k) eligibility (employer-assigned — quasi-exogenous instrument)",
    "age":     "Age in years",
    "inc":     "Annual family income — higher earners both participate more AND save more",
    "fsize":   "Family size — larger families may have less disposable income",
    "educ":    "Years of education — proxy for financial literacy and earnings potential",
    "marr":    "Binary: married head of household",
    "twoearn": "Binary: household has two earners",
    "pira":    "Binary: holds an IRA account — strong proxy for savings propensity",
}

_EXPECTED_N = 9_915
_BINARY_COLS = {"p401", "e401", "marr", "twoearn", "pira"}

# ── Loading ────────────────────────────────────────────────────────────────────

def load_401k(readable_labels: bool = False) -> pd.DataFrame:
    """Load and validate the 401(k) dataset via doubleml.

    Parameters
    ----------
    readable_labels : bool
        If True, rename columns to human-readable strings.
        Default False keeps original variable names.

    Returns
    -------
    pd.DataFrame  with N=9,915 rows and 10 columns.

    Raises
    ------
    ImportError  if doubleml is not installed.
    ValueError   if the loaded data fails schema validation.
    """
    try:
        from doubleml.datasets import fetch_401K
    except ImportError as e:
        raise ImportError(
            "doubleml is required. Install with: uv add doubleml"
        ) from e

    df_raw = fetch_401K(return_type="DataFrame")

    cols = list(COLUMN_LABELS.keys())

    missing = [c for c in cols if c not in df_raw.columns]
    if missing:
        raise ValueError(
            f"Dataset is missing expected columns: {missing}. "
            f"Available columns: {list(df_raw.columns)}"
        )

    df = df_raw[cols].copy().reset_index(drop=True)

    # ── Validate shape ─────────────────────────────────────────────────────────
    if len(df) != _EXPECTED_N:
        raise ValueError(
            f"Expected {_EXPECTED_N:,} rows, got {len(df):,}. "
            "The dataset may have changed upstream."
        )

    # ── Validate binary columns ────────────────────────────────────────────────
    for col in _BINARY_COLS:
        unique = set(df[col].unique())
        if not unique.issubset({0, 1}):
            raise ValueError(
                f"Column '{col}' should be binary (0/1), got unique values: {unique}"
            )

    # ── Validate no nulls ──────────────────────────────────────────────────────
    null_counts = df.isnull().sum()
    if null_counts.any():
        raise ValueError(
            f"Dataset contains null values:\n{null_counts[null_counts > 0]}"
        )

    if readable_labels:
        df = df.rename(columns=COLUMN_LABELS)

    return df


# ── Feature Groups ─────────────────────────────────────────────────────────────

def get_feature_groups() -> tuple[str, str, str, list[str]]:
    """Return canonical (outcome, treatment, instrument, covariates) names.

    Returns
    -------
    outcome    : 'net_tfa'
    treatment  : 'p401'
    instrument : 'e401'
    covariates : list of 7 covariate column names
    """
    outcome    = "net_tfa"
    treatment  = "p401"
    instrument = "e401"
    covariates = ["age", "inc", "fsize", "educ", "marr", "twoearn", "pira"]
    return outcome, treatment, instrument, covariates
