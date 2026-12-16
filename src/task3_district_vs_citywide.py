from pathlib import Path
import numpy as np
import pandas as pd
from clean_data import load_cleaned_csvs


def run_greedy(df: pd.DataFrame, budget: float) -> set[str]:
    ordered = df.assign(_pid=df["project_id"].astype(int)).sort_values(
        ["votes", "cost", "_pid"], ascending=[False, True, True]
    )
    funded, spent = set(), 0.0
    for r in ordered.itertuples():
        if spent + r.cost <= budget:
            funded.add(r.project_id)
            spent += r.cost
    return funded


def allocate_top1_per_district(df: pd.DataFrame, total_budget: float) -> set[str]:
    funded, spent = set(), 0.0
    for _, sub in df.sort_values("district_number").groupby("district_number"):
        ordered = sub.assign(_pid=sub["project_id"].astype(int)).sort_values(
            ["votes", "cost", "_pid"], ascending=[False, True, True]
        )
        for r in ordered.itertuples():
            if spent + r.cost <= total_budget:
                funded.add(r.project_id)
                spent += r.cost
                break
    rem = total_budget - spent
    funded |= run_greedy(df[~df["project_id"].isin(funded)], rem)
    return funded


def allocate_district_quota(df: pd.DataFrame, total_budget: float, rollover: bool = False) -> set[str]:
    per_dist = total_budget / df["district_number"].nunique()
    funded = set()
    for _, sub in df.groupby("district_number"):
        funded |= run_greedy(sub, per_dist)
    if rollover:
        rem = total_budget - df.loc[df["project_id"].isin(funded), "cost"].sum()
        funded |= run_greedy(df[~df["project_id"].isin(funded)], rem)
    return funded


def classify_voter_district(ballot_districts: list[str]) -> str:
    if not ballot_districts:
        return "Unknown"
    counts = pd.Series(ballot_districts).value_counts()
    if len(counts) > 1 and counts.iloc[0] == counts.iloc[1]:
        return "Cross-district (no majority)"
    return str(counts.index[0])


def main() -> None:
    projects, ballots, _, _, metadata = load_cleaned_csvs()
    budget = float(metadata["budget"])

    rules = {
        "city": run_greedy(projects, budget),
        "top1": allocate_top1_per_district(projects, budget),
        "dist": allocate_district_quota(projects, budget, rollover=False),
        "roll": allocate_district_quota(projects, budget, rollover=True),
    }

    out = Path("results/task3")
    out.mkdir(parents=True, exist_ok=True)

    df = projects.copy()
    for k, fset in rules.items():
        df[f"{k}_proj"] = df["project_id"].isin(fset)
        df[f"{k}_eur"] = np.where(df[f"{k}_proj"], df["cost"], 0.0)

    d_sum = df.groupby(["district_number", "district"], as_index=False).agg(
        n_projects=("project_id", "count"),
        requested_eur=("cost", "sum"),
        total_votes=("votes", "sum"),
        city_projects=("city_proj", "sum"),
        top1_projects=("top1_proj", "sum"),
        dist_projects=("dist_proj", "sum"),
        roll_projects=("roll_proj", "sum"),
        city_eur=("city_eur", "sum"),
        top1_eur=("top1_eur", "sum"),
        dist_eur=("dist_eur", "sum"),
        roll_eur=("roll_eur", "sum"),
    ).sort_values("total_votes", ascending=False)
    d_sum["delta_eur_top1_vs_city"] = d_sum["top1_eur"] - d_sum["city_eur"]
    d_sum["delta_eur_strict_vs_city"] = d_sum["dist_eur"] - d_sum["city_eur"]
    d_sum.to_csv(out / "district_comparison.csv", index=False)

    p2d = dict(zip(projects["project_id"], projects["district"]))
    rows = []
    for r in ballots.itertuples():
        b = r.project_ids
        u = {k: sum(p in fset for p in b) for k, fset in rules.items()}
        bd = [p2d[p] for p in b if p in p2d]
        rows.append({
            "voter_id": r.voter_id,
            "primary_district": classify_voter_district(bd),
            "u_city": u["city"], "u_top1": u["top1"], "u_dist": u["dist"], "u_roll": u["roll"],
            "diff_top1": u["top1"] - u["city"],
            "diff_strict": u["dist"] - u["city"],
        })
    ve = pd.DataFrame(rows)
    v_sum = ve.groupby("primary_district", as_index=False).agg(
        voters=("voter_id", "count"),
        mean_u_city=("u_city", "mean"),
        mean_u_top1=("u_top1", "mean"),
        mean_u_dist=("u_dist", "mean"),
        mean_u_roll=("u_roll", "mean"),
        pct_rep_city=("u_city", lambda s: (s >= 1).mean() * 100),
        pct_rep_top1=("u_top1", lambda s: (s >= 1).mean() * 100),
        pct_rep_dist=("u_dist", lambda s: (s >= 1).mean() * 100),
        pct_gain_strict=("diff_strict", lambda s: (s > 0).mean() * 100),
        pct_lose_strict=("diff_strict", lambda s: (s < 0).mean() * 100),
    ).sort_values("voters", ascending=False)
    v_sum.to_csv(out / "voter_impact_by_district.csv", index=False)

    labels = [
        ("Citywide Greedy", "city"),
        ("Top-1/District + Citywide", "top1"),
        ("District-Quota (400k)", "dist"),
        ("District-Quota + Rollover", "roll"),
    ]
    for lbl, k in labels:
        sub = projects[projects["project_id"].isin(rules[k])]
        rep = (ve[f"u_{k}"] >= 1).mean() * 100
        print(f"{lbl:27s} | Proy: {len(sub):3d} | Gastado: {sub['cost'].sum():10,.0f} € | Utilidad media: {ve[f'u_{k}'].mean():.2f} | Rep: {rep:.2f}%")


if __name__ == "__main__":
    main()
