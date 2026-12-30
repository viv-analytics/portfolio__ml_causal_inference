import pandas as pd
import pytest

from causal_401k.data import CONTROLS, EXPECTED_ROWS, OUTCOMES, validate


def sample():
    df = pd.DataFrame(1, index=range(EXPECTED_ROWS), columns=[*OUTCOMES, "e401", "p401", *CONTROLS])
    df.loc[: EXPECTED_ROWS // 2, ["e401", "p401"]] = 0
    return df


def test_valid_sample_passes():
    assert len(validate(sample().assign(extra=1)).columns) == len(OUTCOMES) + 2 + len(CONTROLS)


@pytest.mark.parametrize("change", [
    lambda d: d.drop(columns="tw"),
    lambda d: d.iloc[1:],
    lambda d: d.assign(age=None),
    lambda d: d.assign(marr=2),
    lambda d: d.assign(p401=1),
])
def test_wrong_samples_are_refused(change):
    with pytest.raises(ValueError):
        validate(change(sample()))
