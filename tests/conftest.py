"""Simulated households with a known effect. Only the data test needs the internet."""

import numpy as np
import pandas as pd
import pytest


@pytest.fixture(scope="session")
def sim():
    rng = np.random.default_rng(0)
    n = 6000
    income, age, motive = rng.normal(size=n), rng.normal(size=n), rng.normal(size=n)
    offer = rng.binomial(1, 1 / (1 + np.exp(-0.8 * income)))
    joins = offer * rng.binomial(1, 1 / (1 + np.exp(-(0.5 + motive))))
    effect = 2.0 + income
    wealth = 3 * income + age + 2 * motive + effect * joins + rng.normal(size=n)
    df = pd.DataFrame({"income": income, "age": age, "offer": offer, "joins": joins, "wealth": wealth})
    # Joining depends on the motive only, so the average effect on all who would join is 2.
    would_join = np.mean(1 / (1 + np.exp(-(0.5 + rng.normal(size=200_000)))))
    return df, {"offer": 2 * would_join, "joiners": 2.0, "participants": effect[joins == 1].mean()}
