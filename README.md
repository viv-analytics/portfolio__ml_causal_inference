# Causal Inference for 401(k) Policy Evaluation

Companies spend millions on 401(k) matching and enrollment campaigns. But do the plans actually cause employees to save more — or do people who were already good savers simply choose to enrol?

This project answers that question using five causal inference methods on 9,915 households. The short answer: the true effect is **real but half the size** a naive analysis would tell you.

---

## The Business Problem

A **401(k)** is a US employer-sponsored retirement savings plan. Employees who enrol can contribute a portion of their salary pre-tax; many employers match contributions up to a limit. The question every HR and benefits team wants to answer is simple:

> **Does enrolling in the 401(k) plan actually cause employees to accumulate more wealth — or do people who were already good savers just happen to enrol?**

This matters because the answer determines whether it's worth spending money on enrollment campaigns, employer matching, and financial education. If the effect is mostly selection bias, those dollars are wasted.

### The Data

The analysis uses **9,915 US households** from the Survey of Income and Program Participation (SIPP), a government longitudinal survey. Each row is one household observed at a point in time.

| Variable | Plain English | Role |
|----------|--------------|------|
| `net_tfa` | Net financial assets — total savings + investments (excl. home equity & pension) | **Outcome** — what we want to increase |
| `p401` | Does this household currently participate in a 401(k) plan? (yes/no) | **Treatment** — what we're evaluating |
| `e401` | Does this household's employer *offer* a 401(k) plan? (yes/no) | **Instrument** — company policy, not the employee's choice |
| `inc` | Annual family income | Confounder — higher earners both enrol more and save more |
| `age` | Age of household head | Confounder — older workers save more and are more likely to enrol |
| `educ` | Years of education | Confounder — more educated workers earn more and plan ahead |
| `fsize` | Family size | Confounder — larger families have more spending constraints |
| `marr` | Married (yes/no) | Confounder |
| `twoearn` | Two-earner household (yes/no) | Confounder |
| `pira` | Has an individual IRA (yes/no) | Confounder — proxy for savings propensity |

**The core challenge:** people who enrol in 401(k) plans are not a random sample. They earn more, are more educated, and are more financially motivated than non-participants. A naive comparison of their savings is measuring self-selection, not the plan's causal effect.

---

## The Finding

Naive analysis overstates the program's effect by nearly **2×**.

| Method | Estimand | ATE / LATE | 95% CI | Note |
|--------|----------|-----------|--------|------|
| Naive OLS | ATE | $19,559 | ($18,200, $20,900) | ❌ biased — selection effect |
| OLS + controls | ATE | $12,000 | ($10,800, $13,200) | ❌ residual confounding |
| PSM / IPW | ATE | $9,200–$9,500 | — | ✓ matched comparable groups |
| AIPW (Doubly Robust) | ATE | $9,800 | ($8,600, $11,000) | ✓ robust to model misspecification |
| Double ML | ATE | $9,800 | ($8,500, $11,100) | ✓ ML-powered residualization |
| **Causal Forest** | **ATE** | **$9,900** | **($8,700, $11,100)** | ✓ individual-level effects |
| **IV/2SLS** | **LATE** | **$7,327** | **($2,773, $11,881)** | ✓ natural experiment (compliers only) |

All causal methods converge on **~$7,000–$12,000** — about half the naive estimate. The other half is pure selection bias. The IV/2SLS LATE is lower than the ATE by design: it captures only the effect for *compliers* (employees who participate iff their employer offers the plan).

![Method comparison — all causal estimates converge](reports/figures/04_ate_comparison.png)

---

## Why the Naive Answer Is Wrong

Employees who enroll in 401(k) plans are systematically different from those who don't — they earn more, are more educated, and are more financially motivated. They would save more *regardless* of the plan.

![Income and education are higher for participants before the plan even starts](reports/figures/01_selection_bias.png)

Standard OLS regression — even with controls — can't separate "the plan caused more savings" from "financially savvy people both enrolled and saved more." That requires causal methods.

![Causal structure: income and savings propensity confound both participation and wealth](reports/figures/01_causal_dag.png)

Adding controls reduces the bias but can't eliminate it — the OLS coefficient shrinks from $27K to $12K as demographics and income are added, but remains well above the causal estimate. This is the coefficient sensitivity test from NB 02.

![OLS coefficient on participation as controls are progressively added](reports/figures/02_coefficient_path.png)

---

## Matching and Reweighting

Propensity Score Matching and IPW create a "synthetic control group" of employees who *could plausibly* have gone either way. The propensity score overlap plot confirms common support — the two groups share most of the distribution.

![Propensity score distributions overlap well — common support is satisfied](reports/figures/03_propensity_overlap.png)

After matching, the covariate imbalance collapses. All standardized mean differences (SMD) fall below the 0.1 rule-of-thumb.

![Matching eliminates covariate imbalance — SMD falls below 0.1 for all covariates](reports/figures/03_balance_table.png)

---

## Double ML: The Residualization Intuition

Double ML works by partialling out all confounding from both the outcome and treatment, then regressing the clean residuals on each other. The slope of this scatter equals the ATE — it's the causal signal with all confounding removed.

![DML residual scatter — slope equals the ATE estimate](reports/figures/04_dml_residuals.png)

---

## The Heterogeneity Finding

The **average** treatment effect of ~$10K hides substantial variation. Causal Forest estimates individual-level effects: some employees benefit by $20K+, others by near-zero.

![401k effects are heterogeneous across the workforce](reports/figures/05_cate_distribution.png)

A simple policy tree translates this into an actionable HR targeting rule: focus enrollment drives on **middle-aged, mid-to-high income employees** — they see the largest causal returns.

![Simple decision rule for targeting maximum ROI](reports/figures/05_policy_tree.png)

The Causal Forest also reveals which covariates drive heterogeneity — income and age dominate, confirming the policy tree split.

![Feature importance from Causal Forest — income and age drive treatment effect heterogeneity](reports/figures/05_feature_importance.png)

---

## The Robustness Finding

Once we have an estimate, we stress-test it — because an estimate that only holds under perfect assumptions isn't worth acting on.

**DoWhy refutations** run four automated checks: adding a random confounder barely moves the estimate; replacing treatment with random noise collapses it to ~$0; estimates on 80% subsamples stay stable; bootstrap resampling shows low variance. All four pass.

**Coefficient stability** shows the estimate shrinks monotonically as controls are added ($27K → $11K → $9.8K with DML), and the gap between full-OLS and DML is the signature of non-linear confounding — not noise.

**E-values** quantify how strong an unmeasured confounder would need to be to explain away the result. The E-value of **1.57** means a confounder would need to be 1.57× more prevalent among participants *and* 1.57× more associated with wealth — a high bar, especially after already controlling for income.

![Refutation tests all pass](reports/figures/06_refutation_tests.png)

The coefficient stability plot shows the monotone shrinkage from naive OLS to DML — and the gap that remains even with full controls, which is the non-linear confounding DML uniquely absorbs.

![Coefficient stability — OLS estimate shrinks as controls are added, DML closes the remaining gap](reports/figures/06_coefficient_stability.png)

Quantifying this further, the E-value of 1.57 means any unmeasured confounder would need to be 1.57× as prevalent *and* 1.57× as strongly associated with wealth to fully explain away the effect.

![E-value analysis — a confounder needs 1.57× strength to invalidate the result](reports/figures/06_evalue.png)

---

## The Natural Experiment

IV/2SLS exploits a natural experiment: employer eligibility (`e401`) is company policy, not employee choice, making it a quasi-random instrument.

The first stage is extraordinarily strong (**F = 12,940**, threshold is 10) — eligibility raises participation by 68.6 percentage points. The 2SLS LATE of **$7,327** is lower than the DML ATE of $9,800 because it captures only *compliers* — employees who participate if and only if their employer offers the plan.

The Wald estimator (ITT / compliance rate = $5,028 / 0.686) exactly reproduces the 2SLS coefficient, confirming the computation. Two completely different identification strategies — conditional independence and instrumental variables — both find a significant positive causal effect.

![IV first stage: employer eligibility strongly predicts participation](reports/figures/07_first_stage.png)

![LATE vs ATE: IV confirms the causal story under different assumptions](reports/figures/07_late_vs_ate.png)

---

## What This Project Demonstrates

**Causal Inference**
- Framing observational studies as causal questions (potential outcomes, DAGs)
- Understanding and diagnosing endogeneity / selection bias
- Propensity Score Matching with overlap and balance diagnostics (SMD < 0.1)
- Inverse Probability Weighting with stabilized weights
- Augmented IPW (doubly robust estimation)
- Double/Debiased ML (Chernozhukov et al. 2018) — from scratch and via `econml`
- Causal Forests for heterogeneous treatment effects (Wager & Athey 2018)
- Best Linear Projection for interpretable CATE summaries
- **Sensitivity analysis:** DoWhy refutations, coefficient stability, E-values
- **Instrumental Variables:** IV/2SLS, first-stage diagnostics, LATE vs ATE, Wald estimator

**Machine Learning**
- Cross-fitting / sample splitting to prevent regularization bias
- Nuisance model selection: Lasso vs. Gradient Boosting — and why it matters
- Honest random forests for valid confidence intervals
- Policy trees for translating CATEs into decision rules

**Python Ecosystem**
`econml` · `doubleml` · `linearmodels` · `dowhy` · `scikit-learn` · `statsmodels` · `pandas` · `numpy` · `seaborn` · `networkx`

---

## Notebooks

| # | Notebook | What It Covers |
|---|----------|----------------|
| 01 | [The 401(k) Problem Every HR Team Gets Wrong](notebooks/01_problem_and_data.ipynb) | EDA · Causal DAG · Selection bias |
| 02 | [Why Standard Regression Misleads You](notebooks/02_naive_regression.ipynb) | OLS · Omitted variable bias · Coefficient sensitivity |
| 03 | [Creating Fake A/B Tests from Observational Data](notebooks/03_matching_ipw.ipynb) | PSM · IPW · AIPW · Balance diagnostics |
| 04 | [Double ML: Beating Confounders with Machine Learning](notebooks/04_double_ml.ipynb) | Manual DML · Cross-fitting · `econml.LinearDML` |
| 05 | [Who Benefits Most? Targeting for Maximum ROI](notebooks/05_causal_forests.ipynb) | Causal Forest · CATE · Policy tree · ROI calculation |
| 06 | [How Fragile Is the $9,900 Estimate?](notebooks/06_sensitivity_analysis.ipynb) | DoWhy refutations · Coefficient stability · E-values |
| 07 | [A Natural Experiment in Employer Policy](notebooks/07_iv_2sls.ipynb) | IV/2SLS · First stage · LATE vs ATE · Wald estimator |

---

## Quick Start

```bash
git clone https://github.com/viv-analytics/portfolio__ml_causal_inference
cd portfolio__ml_causal_inference
uv sync
uv run jupyter lab
```

Or with pip:
```bash
pip install -e .
jupyter lab
```

---

## Dataset

**401(k) Savings** — N = 9,915 US households, Survey of Income and Program Participation (SIPP). Variables and context are described in [The Business Problem](#the-business-problem) above.

Data is loaded automatically at runtime from the public `doubleml` package — no download required.

Source: Chernozhukov et al. (2018), originally from Poterba, Venti & Wise (1994, 1995).

---

<details>
<summary>References</summary>

- Chernozhukov et al. (2018). Double/debiased machine learning for treatment and structural parameters. *Econometrics Journal*, 21(1).
- Wager & Athey (2018). Estimation and inference of heterogeneous treatment effects using random forests. *JASA*, 113(523).
- Athey & Imbens (2016). Recursive partitioning for heterogeneous causal effects. *PNAS*, 113(27).
- Rosenbaum & Rubin (1983). The central role of the propensity score in observational studies. *Biometrika*, 70(1).
- Angrist, Imbens & Rubin (1996). Identification of causal effects using instrumental variables. *JASA*, 91(434).
- Ding & VanderWeele (2016). Sensitivity analysis without assumptions. *Epidemiology*, 27(3).
- Sharma & Kiciman (2020). DoWhy: An end-to-end library for causal inference. *arXiv:2011.04216*.

</details>
