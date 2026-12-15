"""Step 4: does cost still matter once we account for category and district?

Problem: expensive projects might get more votes NOT because of their cost,
but because they are in districts where many people vote, or in popular themes.

Solution: a linear regression on logarithms
    log(votes) = a + b * log(cost) + (category effects) + (district effects)
- b tells us how votes change with cost, "all else being equal":
  doubling the cost multiplies votes by 2**b.
- R² tells us how much of the differences in votes each model explains (0 to 1).
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

from pb_loader import load_pb

HERE = Path(__file__).resolve().parent
(HERE / "figures").mkdir(exist_ok=True)
(HERE / "results").mkdir(exist_ok=True)

meta, projects, votes = load_pb()
projects["log_votes"] = np.log(projects["votes"])
projects["log_cost"] = np.log(projects["cost"])

# 1. Four models, from simple to complete
models = {
    "cost only": "log_votes ~ log_cost",
    "category only": "log_votes ~ C(category)",
    "district only": "log_votes ~ C(district_n)",
    "cost + category + district": "log_votes ~ log_cost + C(category) + C(district_n)",
}
rows = []
for name, formula in models.items():
    fit = smf.ols(formula, data=projects).fit()
    b = fit.params.get("log_cost", np.nan)
    rows.append({
        "model": name,
        "cost_coefficient_b": b,
        "p_value_cost": fit.pvalues.get("log_cost", np.nan),
        "votes_change_if_cost_doubles_pct": 100 * (2 ** b - 1) if not np.isnan(b) else np.nan,
        "R2": fit.rsquared,
    })
results = pd.DataFrame(rows).set_index("model").round(3)
print(results.to_string())
results.to_csv(HERE / "results" / "04_regression.csv")

full = results.loc["cost + category + district"]
print(f"\nWith category and district controlled, doubling a project's cost is associated with "
      f"{full['votes_change_if_cost_doubles_pct']:+.0f}% votes (p = {full['p_value_cost']:.3f}).")
print(f"Variance explained: cost alone {results.loc['cost only', 'R2']:.0%}, "
      f"category alone {results.loc['category only', 'R2']:.0%}, "
      f"district alone {results.loc['district only', 'R2']:.0%}, "
      f"all together {full['R2']:.0%}.")

# 2. Robustness check: the cost-votes correlation inside each district
inside = (projects.groupby("district_n")
          .apply(lambda d: stats.spearmanr(d["cost"], d["votes"])[0], include_groups=False)
          .rename("spearman_rho"))
print(f"\nCorrelation cost-votes inside each district: positive in {(inside > 0).sum()} of {len(inside)} "
      f"districts (median rho = {inside.median():.2f}).")
inside.round(2).to_csv(HERE / "results" / "04_within_district_correlation.csv")

# 3. Figure: how much of the variation in votes does each factor explain?
order = ["cost only", "category only", "district only", "cost + category + district"]
nice = ["Cost", "Category", "District", "All three"]
r2 = results.loc[order, "R2"] * 100
fig, ax = plt.subplots(figsize=(7, 3.6))
ax.barh(nice[::-1], r2[::-1], color=["#9aa7b4", "#257de0", "#9aa7b4", "#9aa7b4"], height=0.6)
for i, v in enumerate(r2[::-1]):
    ax.text(v, i, f" {v:.0f}%", va="center", fontsize=9)
ax.set_xlabel("Share of the differences in votes explained (R², %)")
ax.set_title("What explains how many votes a project gets?")
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="x", color="#e7e7e7")
ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(HERE / "figures" / "04_what_explains_votes.png", dpi=150)
print("\nSaved: figures/04_what_explains_votes.png, results/04_regression.csv, "
      "results/04_within_district_correlation.csv")