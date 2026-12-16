"""Step 5: looking at the voters. Do they pick expensive projects more than chance?

Steps 2-4 looked at projects. Here we look at the 7,260 ballots (3 projects each).
If voters ignored cost and picked 3 projects at random, how many "big" projects
(> 150,000 €) would a ballot contain? We compare that with what voters actually did.

The random benchmark follows a hypergeometric distribution: drawing 3 projects
without replacement from 183, of which K are big. A chi-square test tells us
whether the observed ballots differ from random picking (p < 0.05 -> they do).
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from pb_loader import load_pb

HERE = Path(__file__).resolve().parent
(HERE / "figures").mkdir(exist_ok=True)
(HERE / "results").mkdir(exist_ok=True)

meta, projects, votes = load_pb()
cost = dict(zip(projects["project_id"], projects["cost"]))
BIG = 150_000

# 1. Average cost of what voters picked vs the average project on the ballot paper
picked = np.array([cost[p] for ballot in votes["ballot"] for p in ballot])
print(f"Average cost of a project voters picked: {picked.mean():>9,.0f} €")
print(f"Average cost of all projects offered:    {projects['cost'].mean():>9,.0f} €")
print(f"Median: {np.median(picked):,.0f} € picked vs {projects['cost'].median():,.0f} € offered\n")

# 2. Number of big projects per ballot: observed vs random picking
votes["n_big"] = votes["ballot"].map(lambda b: sum(cost[p] > BIG for p in b))
n_projects, n_big_projects, n_voters = len(projects), int((projects["cost"] > BIG).sum()), len(votes)

observed = votes["n_big"].value_counts().reindex(range(4), fill_value=0)
expected = pd.Series(stats.hypergeom(n_projects, n_big_projects, 3).pmf(range(4)) * n_voters, index=range(4))
comparison = pd.DataFrame({
    "observed_ballots": observed,
    "expected_if_random": expected.round(0),
    "observed_pct": (100 * observed / n_voters).round(1),
    "expected_pct": (100 * expected / n_voters).round(1),
})
comparison.index.name = "big_projects_in_ballot"
print(f"Big projects (> {BIG:,} €): {n_big_projects} of {n_projects}")
print(comparison.to_string())
comparison.to_csv(HERE / "results" / "05_big_projects_per_ballot.csv")

chi2, p = stats.chisquare(observed, expected)
obs_mean, exp_mean = votes["n_big"].mean(), 3 * n_big_projects / n_projects
print(f"\nBig projects per ballot: observed {obs_mean:.2f}, expected if random {exp_mean:.2f} "
      f"({obs_mean / exp_mean - 1:+.0%})")
print(f"Chi-square test vs random picking: chi2 = {chi2:.0f}, p = {p:.2g}")
share_cap = votes["ballot"].map(lambda b: any(cost[p] == 250_000 for p in b)).mean()
print(f"Ballots with at least one project at the 250k cap: {share_cap:.0%}")

# 3. Figure: observed vs random
x = np.arange(4)
fig, ax = plt.subplots(figsize=(7, 3.8))
ax.bar(x - 0.2, comparison["expected_pct"], 0.38, color="#9aa7b4", label="if voters picked at random")
ax.bar(x + 0.2, comparison["observed_pct"], 0.38, color="#257de0", label="what voters actually picked")
for i in x:
    ax.text(i - 0.2, comparison["expected_pct"][i], f"{comparison['expected_pct'][i]:.0f}%",
            ha="center", va="bottom", fontsize=8)
    ax.text(i + 0.2, comparison["observed_pct"][i], f"{comparison['observed_pct'][i]:.0f}%",
            ha="center", va="bottom", fontsize=8)
ax.set_xticks(x)
ax.set_xticklabels(["0", "1", "2", "3"])
ax.set_xlabel(f"Number of big projects (> {BIG // 1000}k €) in the ballot")
ax.set_ylabel("% of ballots")
ax.set_title("Voters pick big projects more often than chance")
ax.legend(frameon=False)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", color="#e7e7e7")
ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(HERE / "figures" / "05_big_projects_per_ballot.png", dpi=150)
print("\nSaved: figures/05_big_projects_per_ballot.png and results/05_big_projects_per_ballot.csv")