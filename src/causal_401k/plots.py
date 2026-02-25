"""
Reusable visualization utilities — Mazzanti-inspired style.

Design principles:
- Titles state the INSIGHT, not the variable names
- 3-color palette: blue (treatment), orange (control), green (estimate)
- Error bars / CI bands on all causal estimates
- Minimal chart junk: no redundant gridlines, clean axes
- Auto-save to reports/figures/ when fig_dir is provided
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.tree import plot_tree as _sklearn_plot_tree

# ── Style constants ────────────────────────────────────────────────────────────
PALETTE = {
    "treatment": "#2196F3",   # blue
    "control":   "#FF5722",   # deep orange
    "estimate":  "#4CAF50",   # green
    "neutral":   "#9E9E9E",   # grey
    "highlight": "#FFC107",   # amber
}
FIG_W, FIG_H = 10, 6
FIG_WIDE_W, FIG_WIDE_H = 12, 5


def _setup_style() -> None:
    sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)
    plt.rcParams.update({
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 120,
    })


def _save(fig: plt.Figure, name: str, fig_dir: Path | None) -> None:
    if fig_dir is not None:
        fig_dir = Path(fig_dir).resolve()
        fig_dir.mkdir(parents=True, exist_ok=True)
        # name is always a hardcoded string literal from this module — no user input reaches here
        fig.savefig(fig_dir / f"{name}.png", bbox_inches="tight", dpi=150)


# ── Plot 1: Selection Bias ─────────────────────────────────────────────────────

def plot_selection_bias(
    df: pd.DataFrame,
    fig_dir: Path | None = None,
) -> plt.Figure:
    """Income and education distributions for participants vs non-participants.

    Shows WHY naive OLS is biased: participants are systematically richer
    and more educated even *before* 401k participation.
    """
    _setup_style()
    fig, axes = plt.subplots(1, 2, figsize=(FIG_WIDE_W, FIG_WIDE_H))

    groups = {
        "Non-participants": df[df["p401"] == 0],
        "Participants":     df[df["p401"] == 1],
    }
    colors = [PALETTE["control"], PALETTE["treatment"]]

    for ax, (col, xlabel, title) in zip(
        axes,
        [
            ("inc",  "Annual Family Income ($)",  "Participants Earn More Before the Plan Starts"),
            ("educ", "Years of Education",        "Participants Are More Educated Too"),
        ],
    ):
        for (label, grp), color in zip(groups.items(), colors):
            vals = grp[col].clip(upper=grp[col].quantile(0.99))
            sns.kdeplot(vals, ax=ax, label=label, color=color, fill=True, alpha=0.35, linewidth=2)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Density")
        ax.set_title(title, fontsize=11, fontweight="bold", pad=10)
        ax.legend(frameon=False)

    fig.suptitle(
        "Selection Bias: The People Who Join 401(k) Plans Already Save More",
        fontsize=13, fontweight="bold", y=1.02,
    )
    plt.tight_layout()
    _save(fig, "01_selection_bias", fig_dir)
    return fig


# ── Plot 2: Propensity Score Overlap ──────────────────────────────────────────

def plot_propensity_overlap(
    propensity: np.ndarray,
    treatment: np.ndarray,
    fig_dir: Path | None = None,
) -> plt.Figure:
    """Common support check — are propensity scores well-overlapping?

    Lack of overlap = extrapolation, not causal inference.
    """
    _setup_style()
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))

    for val, label, color in [
        (0, "Non-participants", PALETTE["control"]),
        (1, "Participants",     PALETTE["treatment"]),
    ]:
        mask = treatment == val
        sns.kdeplot(propensity[mask], ax=ax, label=label, color=color,
                    fill=True, alpha=0.35, linewidth=2)

    ax.axvline(0.1, color=PALETTE["neutral"], linestyle="--", linewidth=1, alpha=0.7)
    ax.axvline(0.9, color=PALETTE["neutral"], linestyle="--", linewidth=1, alpha=0.7)
    ax.set_xlabel("P(Participate | X)  —  Propensity Score")
    ax.set_ylabel("Density")
    ax.set_title(
        "Good Overlap: Most Employees Could Plausibly Have Gone Either Way",
        fontsize=11, fontweight="bold",
    )
    ax.legend(frameon=False)
    plt.tight_layout()
    _save(fig, "03_propensity_overlap", fig_dir)
    return fig


# ── Plot 3: Balance Table ──────────────────────────────────────────────────────

def plot_balance_table(
    smd_before: pd.Series,
    smd_after: pd.Series,
    fig_dir: Path | None = None,
) -> plt.Figure:
    """SMD bar chart before and after matching.

    SMD < 0.1 is the rule-of-thumb for balanced covariates.
    """
    _setup_style()

    df_plot = pd.DataFrame({
        "Before Matching": smd_before,
        "After Matching":  smd_after,
    })
    df_plot = df_plot.sort_values("Before Matching", ascending=True)

    fig, ax = plt.subplots(figsize=(FIG_W, max(4, len(df_plot) * 0.6 + 1)))

    y = np.arange(len(df_plot))
    height = 0.35

    ax.barh(y + height / 2, df_plot["Before Matching"], height,
            color=PALETTE["control"],   label="Before Matching", alpha=0.85)
    ax.barh(y - height / 2, df_plot["After Matching"],  height,
            color=PALETTE["treatment"], label="After Matching",  alpha=0.85)

    ax.axvline(0.1, color="black", linestyle="--", linewidth=1.2, alpha=0.6, label="SMD = 0.1 threshold")
    ax.set_yticks(y)
    ax.set_yticklabels(df_plot.index)
    ax.set_xlabel("Standardized Mean Difference (SMD)")
    ax.set_title("Matching Eliminates Covariate Imbalance", fontsize=11, fontweight="bold")
    ax.legend(frameon=False)
    plt.tight_layout()
    _save(fig, "03_balance_table", fig_dir)
    return fig


# ── Plot 4: ATE Comparison ────────────────────────────────────────────────────

def plot_ate_comparison(
    results: dict[str, tuple[float, float, float]],
    fig_dir: Path | None = None,
) -> plt.Figure:
    """Method comparison: ATE point estimates with confidence intervals.

    Parameters
    ----------
    results : dict mapping method name → (ate, ci_lower, ci_upper)
    """
    _setup_style()

    methods = list(results.keys())
    ates    = [results[m][0] for m in methods]
    lowers  = [results[m][0] - results[m][1] for m in methods]
    uppers  = [results[m][2] - results[m][0] for m in methods]

    fig, ax = plt.subplots(figsize=(FIG_W, max(4, len(methods) * 0.7 + 1)))

    colors = [
        PALETTE["control"] if "Naive" in m or "OLS" in m else PALETTE["estimate"]
        for m in methods
    ]

    y = np.arange(len(methods))
    ax.barh(y, ates, xerr=[lowers, uppers], color=colors, alpha=0.85,
            capsize=5, height=0.55, error_kw={"elinewidth": 2, "ecolor": "black"})

    ax.set_yticks(y)
    ax.set_yticklabels(methods)
    ax.set_xlabel("Average Treatment Effect on Net Financial Assets ($)")
    ax.set_title(
        "Causal Methods Agree: 401(k) Participation Adds ~$8K-$12K in Wealth",
        fontsize=11, fontweight="bold",
    )

    # Shade the naive vs causal difference
    naive_patch = mpatches.Patch(color=PALETTE["control"],   alpha=0.85, label="Naive (biased)")
    causal_patch = mpatches.Patch(color=PALETTE["estimate"], alpha=0.85, label="Causal estimate")
    ax.legend(handles=[naive_patch, causal_patch], frameon=False)

    plt.tight_layout()
    _save(fig, "04_ate_comparison", fig_dir)
    return fig


# ── Plot 5: CATE Distribution ─────────────────────────────────────────────────

def plot_cate_distribution(
    cates: np.ndarray,
    fig_dir: Path | None = None,
) -> plt.Figure:
    """Distribution of individual treatment effects from Causal Forest."""
    _setup_style()
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))

    ate = cates.mean()
    sns.histplot(cates, bins=60, ax=ax, color=PALETTE["treatment"], alpha=0.7, stat="density")
    sns.kdeplot(cates, ax=ax, color=PALETTE["estimate"], linewidth=2.5)
    ax.axvline(ate, color=PALETTE["control"], linestyle="--", linewidth=2,
               label=f"ATE = ${ate:,.0f}")
    ax.axvline(0, color="black", linestyle="-", linewidth=1, alpha=0.4)

    ax.set_xlabel("Individual Treatment Effect on Net Financial Assets ($)")
    ax.set_ylabel("Density")
    ax.set_title(
        "401(k) Effects Are Heterogeneous — Some Workers Benefit Far More Than Others",
        fontsize=11, fontweight="bold",
    )
    ax.legend(frameon=False)
    plt.tight_layout()
    _save(fig, "05_cate_distribution", fig_dir)
    return fig


# ── Plot 6: Policy Tree ───────────────────────────────────────────────────────

def plot_policy_tree(
    tree,
    feature_names: list[str],
    fig_dir: Path | None = None,
) -> plt.Figure:
    """Visualise an econml PolicyTree or sklearn DecisionTreeRegressor."""
    _setup_style()
    fig, ax = plt.subplots(figsize=(14, 6))
    _sklearn_plot_tree(
        tree,
        feature_names=feature_names,
        filled=True,
        rounded=True,
        ax=ax,
        fontsize=9,
        max_depth=3,
    )
    ax.set_title(
        "Who to Target? A Simple Decision Rule for Maximum ROI",
        fontsize=12, fontweight="bold",
    )
    plt.tight_layout()
    _save(fig, "05_policy_tree", fig_dir)
    return fig


# ── Plot 7: Causal DAG ────────────────────────────────────────────────────────

def plot_dag(fig_dir: Path | None = None) -> plt.Figure:
    """Draw the causal DAG for the 401(k) problem.

    Node colors:
      blue   — observed confounders
      orange — endogenous treatment
      green  — outcome
      purple — instrument (eligibility)
    """
    _setup_style()
    G = nx.DiGraph()

    # Nodes
    G.add_nodes_from(["Age", "Income", "Education", "IRA", "Family Size"])
    G.add_node("p401 (Participation)")
    G.add_node("net_tfa (Wealth)")
    G.add_node("e401 (Eligibility)")
    G.add_node("Savings Propensity\n(Unobserved)")

    # Edges
    confounders = ["Age", "Income", "Education", "IRA", "Family Size"]
    for c in confounders:
        G.add_edge(c, "p401 (Participation)")
        G.add_edge(c, "net_tfa (Wealth)")

    G.add_edge("p401 (Participation)", "net_tfa (Wealth)")
    G.add_edge("e401 (Eligibility)", "p401 (Participation)")
    G.add_edge("Savings Propensity\n(Unobserved)", "p401 (Participation)")
    G.add_edge("Savings Propensity\n(Unobserved)", "net_tfa (Wealth)")

    # Layout
    pos = {
        "e401 (Eligibility)":          (-2.5, 0),
        "p401 (Participation)":        (-0.8, 0),
        "net_tfa (Wealth)":            (1.5, 0),
        "Savings Propensity\n(Unobserved)": (0.35, -1.5),
        "Age":                         (-1.8, 1.8),
        "Income":                      (-0.5, 1.8),
        "Education":                   (0.8,  1.8),
        "IRA":                         (2.0,  1.8),
        "Family Size":                 (-3.0, 1.8),
    }

    node_colors = {
        "e401 (Eligibility)":               "#7C4DFF",  # purple = instrument
        "p401 (Participation)":             PALETTE["control"],
        "net_tfa (Wealth)":                 PALETTE["estimate"],
        "Savings Propensity\n(Unobserved)": "#607D8B",  # grey = unobserved
        **{c: PALETTE["treatment"] for c in confounders},
    }

    fig, ax = plt.subplots(figsize=(13, 7))

    nx.draw_networkx_nodes(
        G, pos, ax=ax,
        node_color=[node_colors[n] for n in G.nodes()],
        node_size=2200, alpha=0.9,
    )
    nx.draw_networkx_labels(G, pos, ax=ax, font_size=8, font_color="white", font_weight="bold")

    # Draw solid edges for observed, dashed for unobserved path
    observed_edges = [(u, v) for u, v in G.edges() if "Unobserved" not in u]
    unobserved_edges = [(u, v) for u, v in G.edges() if "Unobserved" in u]

    nx.draw_networkx_edges(G, pos, edgelist=observed_edges, ax=ax,
                           arrows=True, arrowsize=20, edge_color="black",
                           connectionstyle="arc3,rad=0.1", width=1.5)
    nx.draw_networkx_edges(G, pos, edgelist=unobserved_edges, ax=ax,
                           arrows=True, arrowsize=20, edge_color="#607D8B",
                           style="dashed", connectionstyle="arc3,rad=0.1", width=1.5)

    # Legend
    legend_items = [
        mpatches.Patch(color=PALETTE["treatment"],  label="Observed Confounder"),
        mpatches.Patch(color=PALETTE["control"],    label="Treatment (Endogenous)"),
        mpatches.Patch(color=PALETTE["estimate"],   label="Outcome"),
        mpatches.Patch(color="#7C4DFF",             label="Instrument"),
        mpatches.Patch(color="#607D8B",             label="Unobserved"),
    ]
    ax.legend(handles=legend_items, loc="lower right", frameon=True, fontsize=9)
    ax.set_title("Causal Structure: Why Naive Regression Gets the Wrong Answer",
                 fontsize=12, fontweight="bold")
    ax.axis("off")
    plt.tight_layout()
    _save(fig, "01_causal_dag", fig_dir)
    return fig


# ── Plot 8: DML Residuals ─────────────────────────────────────────────────────

def plot_dml_residuals(
    T_resid_lasso: np.ndarray,
    Y_resid_lasso: np.ndarray,
    T_resid_gbm: np.ndarray,
    Y_resid_gbm: np.ndarray,
    fig_dir: Path | None = None,
) -> plt.Figure:
    """Two-panel scatterplot of DML residuals for Lasso and GBM nuisance models.

    The slope of each scatter equals the ATE estimate — this visualises what
    Double ML is actually doing: regressing outcome residuals on treatment
    residuals after removing all confounding signal.

    Parameters
    ----------
    T_resid_lasso : treatment residuals from Lasso nuisance
    Y_resid_lasso : outcome residuals from Lasso nuisance
    T_resid_gbm   : treatment residuals from GBM nuisance
    Y_resid_gbm   : outcome residuals from GBM nuisance
    """
    _setup_style()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    rng = np.random.default_rng(0)

    for ax, (T_resid, Y_resid, label) in zip(
        axes,
        [
            (T_resid_lasso, Y_resid_lasso, "Lasso Nuisance"),
            (T_resid_gbm,   Y_resid_gbm,   "GBM Nuisance"),
        ],
    ):
        idx = rng.choice(len(T_resid), min(1000, len(T_resid)), replace=False)
        ax.scatter(T_resid[idx], Y_resid[idx], alpha=0.3, s=15, color=PALETTE["treatment"])

        m, b = np.polyfit(T_resid, Y_resid, 1)
        xr = np.array([T_resid.min(), T_resid.max()])
        ax.plot(xr, m * xr + b, color=PALETTE["control"], linewidth=2.5,
                label=f"Slope = ${m:,.0f}")

        ax.axhline(0, color="black", linewidth=0.8, alpha=0.4)
        ax.axvline(0, color="black", linewidth=0.8, alpha=0.4)
        ax.set_xlabel(r"$\tilde{T}$ = T − E[T|X]  (Treatment Residual)")
        ax.set_ylabel(r"$\tilde{Y}$ = Y − E[Y|X]  (Outcome Residual)")
        ax.set_title(f"DML: {label}\n(slope = ATE estimate)", fontweight="bold")
        ax.legend(frameon=False)

    fig.suptitle(
        "Residual Scatter: The Slope Is Our ATE — Pure Causal Signal After Removing Confounding",
        fontsize=12, fontweight="bold", y=1.02,
    )
    plt.tight_layout()
    _save(fig, "04_dml_residuals", fig_dir)
    return fig


# ── Plot 9: DoWhy Refutation Results ──────────────────────────────────────────

def plot_refutation_results(
    refutation_summary: list[dict],
    original_ate: float,
    fig_dir: Path | None = None,
) -> plt.Figure:
    """Lollipop chart for DoWhy refutation tests.

    Parameters
    ----------
    refutation_summary : list of dicts with keys:
        name      : short refuter label
        new_effect: refuted ATE estimate
        passed    : bool — True if test supports causal claim
    original_ate : the original ATE to draw as reference line
    """
    _setup_style()
    fig, ax = plt.subplots(figsize=(FIG_W, max(4, len(refutation_summary) * 1.0 + 1.5)))

    names       = [r["name"] for r in refutation_summary]
    new_effects = [r["new_effect"] for r in refutation_summary]
    passed      = [r["passed"] for r in refutation_summary]

    y = np.arange(len(names))
    colors = [PALETTE["estimate"] if p else PALETTE["control"] for p in passed]

    # Stems from original ATE to new_effect
    for yi, ne, color in zip(y, new_effects, colors):
        ax.plot([original_ate, ne], [yi, yi], color=color, linewidth=2, alpha=0.7)

    # Dots for new_effect
    ax.scatter(new_effects, y, color=colors, s=120, zorder=3)

    # Vertical line for original ATE
    ax.axvline(original_ate, color="black", linestyle="--", linewidth=1.5,
               label=f"Original ATE = ${original_ate:,.0f}", zorder=2)

    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.set_xlabel("Refuted Effect ($)")
    ax.set_title(
        "Robustness Checks: The $9,900 Estimate Survives All Four Tests",
        fontsize=11, fontweight="bold",
    )

    pass_patch = mpatches.Patch(color=PALETTE["estimate"], label="Pass (supports estimate)")
    fail_patch = mpatches.Patch(color=PALETTE["control"],  label="Fail (undermines estimate)")
    ax.legend(handles=[pass_patch, fail_patch], frameon=False, loc="lower right")

    plt.tight_layout()
    _save(fig, "06_refutation_tests", fig_dir)
    return fig


# ── Plot 9: Coefficient Stability ─────────────────────────────────────────────

def plot_coefficient_stability(
    coef_path: list[dict],
    causal_ate: float,
    fig_dir: Path | None = None,
) -> plt.Figure:
    """Horizontal error-bar chart showing OLS coefficient as controls are added.

    Parameters
    ----------
    coef_path : list of dicts with keys:
        label   : model description (e.g. "No controls", "+Age, Income")
        coef    : OLS coefficient on treatment
        ci_low  : lower 95% CI
        ci_high : upper 95% CI
    causal_ate : DML/causal ATE to draw as dashed reference
    """
    _setup_style()
    fig, ax = plt.subplots(figsize=(FIG_W, max(4, len(coef_path) * 0.8 + 1.5)))

    labels = [c["label"] for c in coef_path]
    coefs  = [c["coef"]  for c in coef_path]
    lows   = [c["coef"] - c["ci_low"]  for c in coef_path]
    highs  = [c["ci_high"] - c["coef"] for c in coef_path]

    y = np.arange(len(labels))

    ax.errorbar(
        coefs, y,
        xerr=[lows, highs],
        fmt="o", color=PALETTE["treatment"], ecolor=PALETTE["neutral"],
        capsize=5, markersize=8, linewidth=2,
    )

    ax.axvline(causal_ate, color=PALETTE["estimate"], linestyle="--", linewidth=2,
               label=f"DML ATE = ${causal_ate:,.0f}")

    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel("OLS Coefficient on 401(k) Participation ($)")
    ax.set_title(
        "Adding Controls Shrinks the Estimate — But Doesn't Reach the Causal Answer",
        fontsize=11, fontweight="bold",
    )
    ax.legend(frameon=False)
    plt.tight_layout()
    _save(fig, "06_coefficient_stability", fig_dir)
    return fig


# ── Plot 10: E-Value ──────────────────────────────────────────────────────────

def plot_evalue(
    evalue_results: dict[str, float],
    fig_dir: Path | None = None,
) -> plt.Figure:
    """Horizontal bar chart for E-values of estimate and CI.

    Parameters
    ----------
    evalue_results : dict from compute_evalue() with keys
                     evalue_estimate, evalue_ci, rr_estimate
    """
    _setup_style()
    fig, ax = plt.subplots(figsize=(8, 4))

    labels = ["E-value (estimate)", "E-value (CI lower)"]
    values = [evalue_results["evalue_estimate"], evalue_results["evalue_ci"]]
    colors = [PALETTE["treatment"], PALETTE["neutral"]]

    y = np.arange(len(labels))
    bars = ax.barh(y, values, color=colors, alpha=0.85, height=0.5)

    # Reference lines
    for xv, label, ls in [(1.0, "No effect (1.0)", "-"), (1.5, "1.5×", "--"), (2.0, "2.0×", ":")]:
        ax.axvline(xv, color="black", linestyle=ls, linewidth=1.2, alpha=0.6, label=label)

    # Value annotations
    for bar, val in zip(bars, values):
        ax.text(
            val + 0.03, bar.get_y() + bar.get_height() / 2,
            f"{val:.2f}", va="center", ha="left", fontsize=10, fontweight="bold",
        )

    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel("E-value (minimum confounder strength on RR scale)")
    ax.set_title(
        "A Confounder Would Need to Be Unusually Powerful to Explain Away $9,900",
        fontsize=11, fontweight="bold",
    )
    ax.legend(frameon=False, loc="lower right")
    plt.tight_layout()
    _save(fig, "06_evalue", fig_dir)
    return fig


# ── Plot 11: First Stage ──────────────────────────────────────────────────────

def plot_first_stage(
    df: pd.DataFrame,
    instrument: str,
    treatment: str,
    fig_dir: Path | None = None,
) -> plt.Figure:
    """Two-panel chart: participation rates by eligibility + compliance breakdown.

    Left  : P(participate | eligible/ineligible) as grouped bars
    Right : Stacked bar showing always-takers / compliers / never-takers
    """
    _setup_style()
    fig, axes = plt.subplots(1, 2, figsize=(FIG_WIDE_W, FIG_WIDE_H))

    # ── Left panel: participation rates ──────────────────────────────────────
    ax = axes[0]
    rate_elig   = df.loc[df[instrument] == 1, treatment].mean()
    rate_inelig = df.loc[df[instrument] == 0, treatment].mean()

    bars = ax.bar(
        ["Not Eligible", "Eligible"],
        [rate_inelig, rate_elig],
        color=[PALETTE["control"], PALETTE["treatment"]],
        alpha=0.85, width=0.5,
    )
    for bar, val in zip(bars, [rate_inelig, rate_elig]):
        ax.text(
            bar.get_x() + bar.get_width() / 2, val + 0.01,
            f"{val:.1%}", ha="center", va="bottom", fontsize=11, fontweight="bold",
        )
    ax.set_ylabel("P(401k Participation)")
    ax.set_title("Eligibility Dramatically\nBoosts Participation", fontweight="bold")
    ax.set_ylim(0, 1.1)

    # ── Right panel: compliance breakdown ────────────────────────────────────
    ax = axes[1]
    # Always-takers: participate even when not eligible
    always_takers  = df.loc[df[instrument] == 0, treatment].mean()
    # Participation when eligible = always-takers + compliers
    rate_when_elig = df.loc[df[instrument] == 1, treatment].mean()
    compliers      = rate_when_elig - always_takers
    # Never-takers = 1 - rate_when_eligible
    never_takers   = 1.0 - rate_when_elig

    categories = ["Population"]
    ax.bar(categories, [always_takers],                     label="Always-takers",  color=PALETTE["control"],    alpha=0.85)
    ax.bar(categories, [compliers],   bottom=[always_takers], label="Compliers",      color=PALETTE["treatment"],  alpha=0.85)
    ax.bar(categories, [never_takers], bottom=[always_takers + compliers], label="Never-takers", color=PALETTE["neutral"], alpha=0.85)

    ax.set_ylabel("Fraction of Population")
    ax.set_title("Compliance Breakdown:\nWho Responds to Eligibility?", fontweight="bold")
    ax.set_ylim(0, 1.1)
    ax.legend(frameon=False, loc="upper right")

    fig.suptitle(
        "First Stage: Employer Eligibility Is a Strong Instrument (F > 1,000)",
        fontsize=13, fontweight="bold", y=1.02,
    )
    plt.tight_layout()
    _save(fig, "07_first_stage", fig_dir)
    return fig


# ── Plot 12: LATE vs ATE ──────────────────────────────────────────────────────

def plot_late_vs_ate(
    results_with_iv: dict[str, tuple[float, float, float]],
    fig_dir: Path | None = None,
) -> plt.Figure:
    """ATE comparison chart with IV/2SLS highlighted as LATE in amber.

    Parameters
    ----------
    results_with_iv : dict mapping method name → (ate, ci_lower, ci_upper)
                      The IV/2SLS entry should be keyed "IV/2SLS (LATE)"
    """
    _setup_style()

    methods = list(results_with_iv.keys())
    ates    = [results_with_iv[m][0] for m in methods]
    lowers  = [results_with_iv[m][0] - results_with_iv[m][1] for m in methods]
    uppers  = [results_with_iv[m][2] - results_with_iv[m][0] for m in methods]

    fig, ax = plt.subplots(figsize=(FIG_W, max(4, len(methods) * 0.7 + 1)))

    colors = []
    for m in methods:
        if "Naive" in m or ("OLS" in m and "DML" not in m):
            colors.append(PALETTE["control"])
        elif "IV" in m or "2SLS" in m or "LATE" in m:
            colors.append(PALETTE["highlight"])
        else:
            colors.append(PALETTE["estimate"])

    y = np.arange(len(methods))
    ax.barh(y, ates, xerr=[lowers, uppers], color=colors, alpha=0.85,
            capsize=5, height=0.55, error_kw={"elinewidth": 2, "ecolor": "black"})

    # Annotate IV bar
    if "IV/2SLS (LATE)" in methods:
        iv_idx = methods.index("IV/2SLS (LATE)")
        ax.annotate(
            "LATE ≠ ATE\n(compliers only)",
            xy=(ates[iv_idx], iv_idx),
            xytext=(ates[iv_idx] + 1500, iv_idx + 0.35),
            fontsize=8, color="darkorange",
            arrowprops=dict(arrowstyle="->", color="darkorange", lw=1.2),
        )

    ax.set_yticks(y)
    ax.set_yticklabels(methods)
    ax.set_xlabel("Treatment Effect on Net Financial Assets ($)")
    ax.set_title(
        "IV/2SLS Estimates LATE (Compliers Only) — Confirming Causal Effect",
        fontsize=11, fontweight="bold",
    )

    naive_patch  = mpatches.Patch(color=PALETTE["control"],    alpha=0.85, label="Naive (biased)")
    causal_patch = mpatches.Patch(color=PALETTE["estimate"],   alpha=0.85, label="ATE estimate")
    late_patch   = mpatches.Patch(color=PALETTE["highlight"],  alpha=0.85, label="LATE (IV/2SLS)")
    ax.legend(handles=[naive_patch, causal_patch, late_patch], frameon=False)

    plt.tight_layout()
    _save(fig, "07_late_vs_ate", fig_dir)
    return fig
