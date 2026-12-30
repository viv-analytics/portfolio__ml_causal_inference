"""The 401(k) sample: 9'915 households from the Survey of Income and Program Participation, 1991."""

from pathlib import Path

import pandas as pd

URL = "https://raw.githubusercontent.com/CausalAIBook/MetricsMLNotebooks/main/data/401k.csv"
CACHE = Path(__file__).resolve().parents[2] / "data" / "raw" / "401k.csv"
EXPECTED_ROWS = 9_915

OFFER = "e401"
PARTICIPATION = "p401"
OUTCOME = "net_tfa"
CONTROLS = ["age", "inc", "fsize", "educ", "marr", "twoearn", "pira"]
OUTCOMES = {
    "net_tfa": "Net financial assets",
    "a401": "Balance in 401(k) plans",
    "net_n401": "Net financial assets outside 401(k)",
    "tw": "Total wealth, with home equity",
}
CONTROL_LABELS = {
    "age": "Age",
    "inc": "Family income",
    "fsize": "Family size",
    "educ": "Years of education",
    "marr": "Married",
    "twoearn": "Two earners",
    "pira": "Has an IRA account",
}
BINARY = [OFFER, PARTICIPATION, "marr", "twoearn", "pira"]


def validate(df: pd.DataFrame) -> pd.DataFrame:
    """Stop if the file does not look like the sample that the analysis was written for."""
    needed = [*OUTCOMES, OFFER, PARTICIPATION, *CONTROLS]
    missing = [c for c in needed if c not in df]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    df = df[needed]
    if len(df) != EXPECTED_ROWS:
        raise ValueError(f"Expected {EXPECTED_ROWS} rows, got {len(df)}")
    if df.isna().any().any():
        raise ValueError("The sample contains missing values")
    if not df[BINARY].isin([0, 1]).all().all():
        raise ValueError("A binary column contains other values than 0 and 1")
    if ((df[PARTICIPATION] == 1) & (df[OFFER] == 0)).any():
        raise ValueError("A household participates without an offer")
    return df.reset_index(drop=True)


def load_401k() -> pd.DataFrame:
    """Download the sample once and read it from `data/raw` afterwards."""
    if not CACHE.exists():
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        pd.read_csv(URL).to_csv(CACHE, index=False)
    return validate(pd.read_csv(CACHE))
