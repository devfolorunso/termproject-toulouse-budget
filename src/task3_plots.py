from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

out_fig = Path("results/task3/figures")
out_fig.mkdir(parents=True, exist_ok=True)

d_df = pd.read_csv("results/task3/district_comparison.csv")
v_df = pd.read_csv("results/task3/voter_impact_by_district.csv")
d_df["short_name"] = d_df["district"].str.extract(r"^(\d+\s*-\s*[^/]+)")[0].str.strip()

# 1. Ganadores y perdedores por presupuesto (Delta EUR)
d_sorted = d_df.sort_values("delta_eur_strict_vs_city")
fig, ax = plt.subplots(figsize=(10, 7))
colors = ["#d95f02" if x < 0 else "#1b9e77" for x in d_sorted["delta_eur_strict_vs_city"]]
ax.barh(d_sorted["short_name"], d_sorted["delta_eur_strict_vs_city"] / 1000, color=colors)
ax.axvline(0, color="black", linewidth=0.9)
ax.set_xlabel("Cambio de presupuesto: District-First (400k) vs Citywide (miles €)")
ax.set_title("Distritos ganadores y perdedores bajo regla District-First (Toulouse 2024)")
ax.grid(axis="x", linestyle="--", alpha=0.4)
plt.tight_layout()
plt.savefig(out_fig / "1_district_budget_delta.png", dpi=200)
plt.close()

# 2. Proyectos financiados por distrito (Citywide vs District-First vs Rollover)
d_votes = d_df.sort_values("total_votes", ascending=True)
y = np.arange(len(d_votes))
h = 0.28
fig, ax = plt.subplots(figsize=(10, 8))
ax.barh(y - h, d_votes["city_projects"], height=h, label="Citywide Greedy", color="#7570b3")
ax.barh(y, d_votes["dist_projects"], height=h, label="District-First (400k)", color="#1b9e77")
ax.barh(y + h, d_votes["roll_projects"], height=h, label="District-First + Rollover", color="#e7298a")
ax.set_yticks(y)
ax.set_yticklabels(d_votes["short_name"])
ax.set_xlabel("Número de proyectos financiados")
ax.set_title("Proyectos financiados por distrito (ordenados por votos totales del distrito)")
ax.legend()
ax.grid(axis="x", linestyle="--", alpha=0.4)
plt.tight_layout()
plt.savefig(out_fig / "2_district_projects_comparison.png", dpi=200)
plt.close()

# 3. Impacto neto en los votantes según su distrito principal
v_sorted = v_df.sort_values("pct_gain_strict")
fig, ax = plt.subplots(figsize=(10, 7))
ax.barh(v_sorted["primary_district"].str.extract(r"^(\d+\s*-\s*[^/]+)")[0], v_sorted["pct_gain_strict"], label="% Votantes que ganan", color="#1b9e77")
ax.barh(v_sorted["primary_district"].str.extract(r"^(\d+\s*-\s*[^/]+)")[0], -v_sorted["pct_lose_strict"], label="% Votantes que pierden", color="#d95f02")
ax.axvline(0, color="black", linewidth=0.9)
ax.set_xlabel("Porcentaje de votantes del distrito (% pierden vs % ganan)")
ax.set_title("Balance de votantes ganadores vs perdedores por distrito principal")
ax.legend()
ax.grid(axis="x", linestyle="--", alpha=0.4)
plt.tight_layout()
plt.savefig(out_fig / "3_voter_winners_losers_by_district.png", dpi=200)
plt.close()
print("Gráficas guardadas en results/task3/figures/")
