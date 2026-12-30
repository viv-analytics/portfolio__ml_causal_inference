# What a 401(k) Plan Does to Household Wealth

Causal inference on 9'915 US households from 1991: the effect of an employer's **offer**, the effect of **joining**, and what can be said about a single household.

**The short version**

- Households with an offer own $19'559 more. Only **$8'288** of this is an effect of the offer (95% interval $6'024 to $10'552).
- It is new wealth and not moved money. Balances in the plan grow by $8'489, and savings elsewhere stay the same (−$127, interval −$2'320 to +$2'065).
- For participants, two strategies with different assumptions agree: **$15'040** after adjustment and **$14'787** through the offer. The raw gap is $27'372.
- For a single household the data settles nothing. **None** of the 90% intervals for the individual effect excludes zero.

![Six estimates from the same data. The raw gap of 27'372 dollars is about twice as large as the effects for participants.](reports/figures/estimands.png)

---

## Question

A 401(k) is a retirement savings plan at the workplace. "Does it work" hides two questions:

1. **Offer:** what happens if an employer offers a plan? A company or a government can decide this.
2. **Participation:** what happens if a household joins? Good savers join more often, so this is harder to answer.

The project leads with the first question, because it needs the weaker assumption.

![Causal graph. Observed characteristics influence the offer, participation and wealth. An unobserved savings motive influences participation and wealth, but by assumption not the offer.](reports/diagrams/causal-dag.png)

Editable source: [`causal-dag.drawio`](reports/diagrams/causal-dag.drawio)

## Approach

- **One set of models for every estimate.** Doubly robust scores with five folds and five repetitions. Differences between the rows come from the question and not from the model.
- **Several learners.** Splines, random forest and boosted trees, plus a linear model as a warning.
- **Checks.** Overlap, balance, a group that cannot be affected, and a sensitivity analysis with income as the benchmark.
- **Who gains.** One half of the sample ranks the households, the other half measures the effect, 21 times.
- **Single households.** Conformal intervals for individual effects with [`pyconformal`](https://github.com/valeman/pyconformal).

![Pipeline of five notebooks: question and data, effect of the offer, participation, who gains, single households.](reports/diagrams/causal-inference-pipeline.png)

Editable source: [`causal-inference-pipeline.drawio`](reports/diagrams/causal-inference-pipeline.drawio)

## Results

### Effect of the offer

| Model | Effect on net financial assets | 95% interval |
|---|---|---|
| Raw gap | $19'559 | $16'790 to $22'329 |
| Splines | $7'558 | $5'215 to $9'901 |
| Random forest | $8'096 | $5'785 to $10'406 |
| **Boosted trees** | **$8'288** | **$6'024 to $10'552** |
| Linear | −$4'637 | −$19'459 to $10'186 |

The linear model breaks at the edge of the data. One household with an income of $242'124, assets of $1.3 million and no offer moves its estimate by about $6'500.

### New savings or moved savings?

![Effects of the offer on four outcomes. The plan balance grows, assets outside the plan do not change.](reports/figures/offer_by_outcome.png)

A full shift from other accounts can be excluded. A partial shift of up to about 27% cannot.

### Participation

| Estimate | Whom it describes | Effect | 95% interval |
|---|---|---|---|
| Raw gap | nobody | $27'372 | $24'075 to $30'668 |
| Adjusted | all households | $11'983 | $9'680 to $14'285 |
| Adjusted | participants | $15'040 | $11'130 to $18'950 |
| Through the offer | participants | $14'787 | $10'143 to $19'432 |
| Through the offer | all who would join | $12'129 | $8'828 to $15'431 |

The last row is the usual instrument estimate (LATE). It is tempting to read the gap between $15'040 and $12'129 as a sign of a hidden savings motive. But these numbers describe different households. Offers go to households with higher incomes, and those gain more. For the **same** households, both strategies agree.

### Who gains?

- The median rises by $4'500, the 90% quantile by $21'706.
- The upper quarter of a causal forest ranking gains $15'339, the lower quarter $2'724. The difference is $12'206 (interval $1'125 to $22'682).
- Ranking by **income alone** separates the households just as well ($12'458). A complex targeting model is not worth it here.

![Effect by quarter of households, ranked by a causal forest and by income. Both rankings show the largest effect in the first quarter.](reports/figures/who_gains.png)

### A single household

The conformal intervals for the individual effect are about $137'000 wide in the median. Their two parts can be tested, and they cover 89.8% and 90.0% of the known outcomes at a target of 90%. The effect itself can never be observed.

![Intervals of 80 random households, all containing zero, next to the narrow interval of the average effect.](reports/figures/individual_effects.png)

## Limits

- **The offer is not randomised.** The analysis assumes that it is as good as random among households with the same age, income, education, family and IRA account.
- **A hidden factor could overturn the result.** It would have to explain 6.0% of what is left of both the offer and wealth. Income, the strongest measured factor, explains 21% and 10%. A second factor of that strength would remove the effect in the worst case. No other measured factor comes close.
- **The way through the offer** also assumes that the offer changes wealth only through joining. Employers with a plan may pay other benefits too.
- **An IRA account may react to the offer.** Without this control the effect is $8'947, so the result hardly depends on it.
- The data is from 1991, a time when the plans were new. The survey weights are not part of this file, so the averages describe the sample and not the US population.
- Dollar effects grow with income. A larger gain in dollars is no larger gain relative to what a household owns.
- The guarantee of the conformal intervals holds approximately, because the probability of an offer is estimated. `pyconformal` is a young package, so its version is pinned.

---

## How to run

Python 3.12 or newer and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pytest
uv run jupyter lab      # notebooks 01 to 05, about 10 minutes in total
```

The data (1.3 MB) is downloaded once from the [companion repository](https://github.com/CausalAIBook/MetricsMLNotebooks) of the book *Applied Causal Inference Powered by ML and AI*.

| Path | Content |
|---|---|
| `src/causal_401k/estimators.py` | Cross-fitting, effects of the offer and of participation |
| `src/causal_401k/heterogeneity.py` | Held-out ranking of households |
| `src/causal_401k/individual.py` | Conformal intervals for single households |
| `tests/` | Checks on simulated households with a known effect, and against `doubleml` |

## References

- Poterba, Venti, Wise (1995). Do 401(k) contributions crowd out other personal saving? *Journal of Public Economics* 58.
- Chernozhukov et al. (2018). Double/debiased machine learning for treatment and structural parameters. *Econometrics Journal* 21.
- Chernozhukov, Cinelli, Newey, Sharma, Syrgkanis (2022). Long story short: omitted variable bias in causal machine learning. *NBER* 30302.
- Chernozhukov, Demirer, Duflo, Fernández-Val (2018). Generic machine learning inference on heterogeneous treatment effects in randomized experiments. *NBER* 24678.
- Lei, Candès (2021). Conformal inference of counterfactuals and individual treatment effects. *JRSS B* 83.
- Frölich (2007). Nonparametric IV estimation of local average treatment effects with covariates. *Journal of Econometrics* 139.

## License

This project is licensed under a custom Personal Use License.

**You are free to:**
- Use the code for personal or educational purposes
- Publish your own fork or modified version on GitHub with attribution

**You are not allowed to:**
- Use this code or its derivatives for commercial purposes
- Resell or redistribute the code as your own product
- Remove or change the license or attribution

For any use beyond personal or educational purposes, please contact the author for written permission.
