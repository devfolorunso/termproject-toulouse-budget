"""Step 3: votes by cost band.

We group projects into 5 cost bands and compare:
- average votes per project       -> do expensive projects get more support?
- votes per 1,000 €                -> how much support does each euro "buy"?
- share of projects vs share of votes
A Kruskal-Wallis test checks whether the vote differences between bands
could be due to chance (p < 0.05 -> real difference).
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

# 1. Assign each project to a cost band
edges = [0, 10_000, 50_000, 150_000, 249_999, 250_000]
labels = ["≤10k", "10–50k", "50–150k", "150–250k", "250k (cap)"]
projects["band"] = pd.cut(projects["cost"], edges, labels=labels, include_lowest=True)
projects["votes_per_1k"] = projects["votes"] / (projects["cost"] / 1000)

# 2. Summary table
table = projects.groupby("band", observed=True).agg(
    projects=("project_id", "count"),
    mean_votes=("votes", "mean"),
    median_votes=("votes", "median"),
    median_votes_per_1k=("votes_per_1k", "median"),
)
table["pct_of_projects"] = 100 * table["projects"] / len(projects)
table["pct_of_votes"] = 100 * projects.groupby("band", observed=True)["votes"].sum() / projects["votes"].sum()
table = table.round(1)
print(table.to_string())
table.to_csv(HERE / "results" / "03_cost_bands.csv")

# 3. Are the differences between bands real?
groups = [g["votes"].values for _, g in projects.groupby("band", observed=True)]
h, p = stats.kruskal(*groups)
print(f"\nKruskal-Wallis test across bands: H = {h:.1f}, p = {p:.4f}")

top, low = table.loc["250k (cap)", "mean_votes"], table.loc[["≤10k", "10–50k"], "mean_votes"].mean()
print(f"Projects at the 250k cap get on average {top:.0f} votes vs ~{low:.0f} for projects under 50k ({top / low:.1f}x).")
ratio = table.loc["≤10k", "median_votes_per_1k"] / table.loc["250k (cap)", "median_votes_per_1k"]
print(f"But per euro, small projects (≤10k) get {ratio:.0f}x more votes than projects at the cap.")

# 4. Figure: two panels
x = np.arange(len(table))
fig, axes = plt.subplots(1, 2, figsize=(11, 4))

axes[0].bar(x, table["mean_votes"], color="#257de0", width=0.6)
axes[0].set_title("Average votes per project")
for i, v in enumerate(table["mean_votes"]):
    axes[0].text(i, v, f"{v:.0f}", ha="center", va="bottom", fontsize=9)

axes[1].bar(x, table["median_votes_per_1k"], color="#257de0", width=0.6)
axes[1].set_yscale("log")
axes[1].set_title("Votes per 1,000 € (median, log scale)")
for i, v in enumerate(table["median_votes_per_1k"]):
    axes[1].text(i, v, f"{v:.1f}", ha="center", va="bottom", fontsize=9)

for ax in axes:
    ax.set_xticks(x)
    ax.set_xticklabels(table.index)
    ax.set_xlabel("Project cost")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e7e7e7")
    ax.set_axisbelow(True)

fig.tight_layout()
fig.savefig(HERE / "figures" / "03_cost_bands.png", dpi=150)
print("\nSaved: figures/03_cost_bands.png and results/03_cost_bands.csv")