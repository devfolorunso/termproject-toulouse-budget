"""Step 2: is there a relationship between a project's cost and its votes?

We use two correlation measures:
- Spearman: compares the RANKINGS (is the 10th most expensive also high in votes?).
  Good here because costs are very skewed (250 € to 250,000 €).
- Pearson on log(cost) and log(votes): linear relationship after taking logarithms,
  so that a 1,000 € -> 2,000 € jump counts the same as 100,000 € -> 200,000 €.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from pb_loader import load_pb

HERE = Path(__file__).resolve().parent
(HERE / "figures").mkdir(exist_ok=True)

meta, projects, votes = load_pb()

# 1. Correlations
rho, p_rho = stats.spearmanr(projects["cost"], projects["votes"])
r_log, p_log = stats.pearsonr(np.log(projects["cost"]), np.log(projects["votes"]))
print(f"Spearman correlation (cost, votes):          rho = {rho:.2f}  (p = {p_rho:.4f})")
print(f"Pearson correlation (log cost, log votes):   r   = {r_log:.2f}  (p = {p_log:.4f})")
print("Interpretation: positive but weak link (0 = none, 1 = perfect).")
print("p < 0.05 means the link is very unlikely to be due to chance.\n")

# 2. Examples at both ends
short = projects.assign(name=projects["name"].str[:55])   # shorten long names for printing
cols = ["name", "cost", "votes"]
print("10 most voted projects:")
print(short.nlargest(10, "votes")[cols].to_string(index=False))
print("\n10 least voted projects:")
print(short.nsmallest(10, "votes")[cols].to_string(index=False))

# 3. Scatter plot with a trend line (log scale on the cost axis)
slope, intercept = np.polyfit(np.log(projects["cost"]), np.log(projects["votes"]), 1)
x = np.logspace(np.log10(projects["cost"].min()), np.log10(projects["cost"].max()), 100)

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.scatter(projects["cost"], projects["votes"], s=25, color="#257de0", alpha=0.75,
           edgecolor="white", linewidth=0.5, label="project")
ax.plot(x, np.exp(intercept) * x ** slope, color="#f47230", linewidth=2, label="trend")
ax.set_xscale("log")
ax.set_xlabel("Project cost (€, log scale)")
ax.set_ylabel("Votes")
ax.set_title(f"Cost vs votes (Spearman rho = {rho:.2f})")
ax.spines[["top", "right"]].set_visible(False)
ax.grid(color="#e7e7e7")
ax.set_axisbelow(True)
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(HERE / "figures" / "02_cost_vs_votes.png", dpi=150)
print("\nSaved figure: task2_cost_vs_votes/figures/02_cost_vs_votes.png")