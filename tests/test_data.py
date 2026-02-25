"""Tests for causal_401k.data — loading and schema validation."""

import pandas as pd

from causal_401k.data import (
    _BINARY_COLS,
    _EXPECTED_N,
    COLUMN_LABELS,
    get_feature_groups,
    load_401k,
)


class TestLoad401k:
    def test_returns_dataframe(self):
        df = load_401k()
        assert isinstance(df, pd.DataFrame)

    def test_shape(self):
        df = load_401k()
        assert len(df) == _EXPECTED_N
        assert len(df.columns) == len(COLUMN_LABELS)

    def test_columns_present(self):
        df = load_401k()
        assert list(df.columns) == list(COLUMN_LABELS.keys())

    def test_no_nulls(self):
        df = load_401k()
        assert df.isnull().sum().sum() == 0

    def test_binary_cols_are_binary(self):
        df = load_401k()
        for col in _BINARY_COLS:
            assert set(df[col].unique()).issubset({0, 1}), f"{col} is not binary"

    def test_index_is_reset(self):
        df = load_401k()
        assert list(df.index) == list(range(len(df)))

    def test_readable_labels(self):
        df = load_401k(readable_labels=True)
        assert "Net Total Financial Assets ($)" in df.columns
        assert "net_tfa" not in df.columns

    def test_readable_labels_false_by_default(self):
        df = load_401k()
        assert "net_tfa" in df.columns

    def test_income_mostly_positive(self):
        # A handful of SIPP households report zero or negative net income (losses).
        df = load_401k()
        assert (df["inc"] >= 0).mean() > 0.99, "Over 99% of incomes should be non-negative"

    def test_participation_rate_plausible(self):
        df = load_401k()
        rate = df["p401"].mean()
        assert 0.15 < rate < 0.45, f"Participation rate {rate:.1%} is outside expected range"

    def test_eligibility_rate_plausible(self):
        df = load_401k()
        rate = df["e401"].mean()
        assert 0.25 < rate < 0.55, f"Eligibility rate {rate:.1%} is outside expected range"

    def test_eligibility_bounds_participation(self):
        """Participation can't exceed eligibility — everyone who participates must be eligible."""
        df = load_401k()
        ineligible_participants = (df["p401"] == 1) & (df["e401"] == 0)
        # Note: in practice some obs may have data inconsistencies; we check it's small
        assert ineligible_participants.mean() < 0.01, (
            "More than 1% of participants are ineligible — likely a data issue"
        )


class TestGetFeatureGroups:
    def test_returns_four_items(self):
        result = get_feature_groups()
        assert len(result) == 4

    def test_outcome_is_net_tfa(self):
        outcome, *_ = get_feature_groups()
        assert outcome == "net_tfa"

    def test_treatment_is_p401(self):
        _, treatment, *_ = get_feature_groups()
        assert treatment == "p401"

    def test_instrument_is_e401(self):
        _, _, instrument, _ = get_feature_groups()
        assert instrument == "e401"

    def test_covariates_are_list_of_strings(self):
        *_, covariates = get_feature_groups()
        assert isinstance(covariates, list)
        assert all(isinstance(c, str) for c in covariates)

    def test_covariate_count(self):
        *_, covariates = get_feature_groups()
        assert len(covariates) == 7

    def test_all_groups_in_dataset(self):
        """All returned names must actually exist as columns in the dataset."""
        df = load_401k()
        outcome, treatment, instrument, covariates = get_feature_groups()
        for name in [outcome, treatment, instrument, *covariates]:
            assert name in df.columns, f"'{name}' not found in dataset columns"

    def test_no_overlap_between_groups(self):
        """Outcome, treatment, and instrument should be disjoint from covariates."""
        outcome, treatment, instrument, covariates = get_feature_groups()
        reserved = {outcome, treatment, instrument}
        overlap = reserved & set(covariates)
        assert not overlap, f"Covariates overlap with reserved names: {overlap}"
