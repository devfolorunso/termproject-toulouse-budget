from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

out_fig = Path("results/task3/figures")
out_fig.mkdir(parents=True, exist_ok=True)

d_df = pd.read_csv("results/task3/district_comparison.csv")
v_df = pd.read_csv("results/task3/voter_impact_by_district.csv")
short = lambda s: s.str.replace(r"^(\d+\s*-\s*[^/]+).*", r"\1", regex=True).str.strip()
d_df["short_name"] = short(d_df["district"])
v_df["short_name"] = short(v_df["primary_district"])

# 1. Cambio de presupuesto por distrito
d_sorted = d_df.sort_values("delta_eur_strict_vs_city")
fig, ax = plt.subplots(figsize=(10, 7))
colors = ["#d95f02" if x < 0 else "#1b9e77" for x in d_sorted["delta_eur_strict_vs_city"]]
ax.barh(d_sorted["short_name"], d_sorted["delta_eur_strict_vs_city"] / 1000, color=colors)
ax.axvline(0, color="black", linewidth=0.9)
ax.set_xlabel("Budget change: District-First (400k) vs Citywide (k€)")
ax.set_title("District Winners & Losers under District-First Rule (Toulouse 2024)")
ax.grid(axis="x", linestyle="--", alpha=0.4)
plt.savefig(out_fig / "1_district_budget_delta.png", dpi=200, bbox_inches="tight")
plt.close()

# 2. Proyectos financiados por distrito
d_votes = d_df.sort_values("total_votes", ascending=True)
y, h = np.arange(len(d_votes)), 0.28
fig, ax = plt.subplots(figsize=(10, 8))
ax.barh(y - h, d_votes["city_projects"], height=h, label="Citywide Greedy", color="#7570b3")
ax.barh(y, d_votes["dist_projects"], height=h, label="District-First (400k)", color="#1b9e77")
ax.barh(y + h, d_votes["roll_projects"], height=h, label="District-First + Rollover", color="#e7298a")
ax.set_yticks(y)
ax.set_yticklabels(d_votes["short_name"])
ax.set_xlabel("Number of funded projects")
ax.set_title("Funded Projects per District (Ordered by Total District Votes)")
ax.legend()
ax.grid(axis="x", linestyle="--", alpha=0.4)
plt.savefig(out_fig / "2_district_projects_comparison.png", dpi=200, bbox_inches="tight")
plt.close()

# 3. Balance de votantes ganadores vs perdedores
v_sorted = v_df.sort_values("pct_gain_strict")
fig, ax = plt.subplots(figsize=(10, 7.5))
ax.barh(v_sorted["short_name"], v_sorted["pct_gain_strict"], label="% Voters gaining", color="#1b9e77")
ax.barh(v_sorted["short_name"], -v_sorted["pct_lose_strict"], label="% Voters losing", color="#d95f02")
ax.axvline(0, color="black", linewidth=0.9)
ax.set_xlabel("Share of voter group (% losing vs % gaining)")
ax.set_title("Voter Winners vs Losers by Primary District (District-First vs Citywide)")
ax.legend()
ax.grid(axis="x", linestyle="--", alpha=0.4)
plt.savefig(out_fig / "3_voter_winners_losers_by_district.png", dpi=200, bbox_inches="tight")
plt.close()
