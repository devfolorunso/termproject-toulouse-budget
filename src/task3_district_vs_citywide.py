from pathlib import Path
import numpy as np
import pandas as pd
from src.loader import load_pb_file


def run_greedy(df: pd.DataFrame, budget: float) -> set[int]:
    ordered = df.sort_values(["votes", "cost", "project_id"], ascending=[False, True, True])
    funded, spent = set(), 0.0
    for r in ordered.itertuples():
        if spent + r.cost <= budget:
            funded.add(r.project_id)
            spent += r.cost
    return funded


def allocate_district_first(df: pd.DataFrame, total_budget: float, rollover: bool = False) -> set[int]:
    districts = sorted(df["district"].unique())
    per_dist = total_budget / len(districts)
    funded = set()
    for d in districts:
        funded |= run_greedy(df[df["district"] == d], per_dist)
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
    meta, projects, votes = load_pb_file()
    budget = float(meta["budget"])

    f_city = run_greedy(projects, budget)
    f_dist = allocate_district_first(projects, budget, rollover=False)
    f_roll = allocate_district_first(projects, budget, rollover=True)

    out = Path("results/task3")
    out.mkdir(parents=True, exist_ok=True)

    df = projects.copy()
    for name, fset in [("city", f_city), ("dist", f_dist), ("roll", f_roll)]:
        df[f"{name}_proj"] = df["project_id"].isin(fset)
        df[f"{name}_eur"] = np.where(df[f"{name}_proj"], df["cost"], 0.0)

    d_sum = df.groupby("district", as_index=False).agg(
        n_projects=("project_id", "count"),
        requested_eur=("cost", "sum"),
        total_votes=("votes", "sum"),
        city_projects=("city_proj", "sum"),
        dist_projects=("dist_proj", "sum"),
        roll_projects=("roll_proj", "sum"),
        city_eur=("city_eur", "sum"),
        dist_eur=("dist_eur", "sum"),
        roll_eur=("roll_eur", "sum"),
    ).sort_values("total_votes", ascending=False)
    d_sum["delta_eur_strict_vs_city"] = d_sum["dist_eur"] - d_sum["city_eur"]
    d_sum["delta_proj_strict_vs_city"] = d_sum["dist_projects"] - d_sum["city_projects"]
    d_sum["delta_eur_roll_vs_city"] = d_sum["roll_eur"] - d_sum["city_eur"]
    d_sum.to_csv(out / "district_comparison.csv", index=False)

    p2d = dict(zip(projects["project_id"], projects["district"]))
    rows = []
    for r in votes.itertuples():
        b = r.vote
        uc, ud, ur = sum(p in f_city for p in b), sum(p in f_dist for p in b), sum(p in f_roll for p in b)
        bd = [p2d[p] for p in b if p in p2d]
        rows.append({
            "voter_id": r.voter_id,
            "primary_district": classify_voter_district(bd),
            "n_unique_districts": len(set(bd)),
            "u_city": uc, "u_dist": ud, "u_roll": ur,
            "diff_strict": ud - uc, "diff_roll": ur - uc,
        })
    ve = pd.DataFrame(rows)
    v_sum = ve.groupby("primary_district", as_index=False).agg(
        voters=("voter_id", "count"),
        mean_u_city=("u_city", "mean"),
        mean_u_dist=("u_dist", "mean"),
        mean_u_roll=("u_roll", "mean"),
        pct_rep_city=("u_city", lambda s: (s >= 1).mean() * 100),
        pct_rep_dist=("u_dist", lambda s: (s >= 1).mean() * 100),
        pct_gain_strict=("diff_strict", lambda s: (s > 0).mean() * 100),
        pct_lose_strict=("diff_strict", lambda s: (s < 0).mean() * 100),
    ).sort_values("voters", ascending=False)
    v_sum.to_csv(out / "voter_impact_by_district.csv", index=False)
    print(v_sum.to_string(index=False))


if __name__ == "__main__":
    main()
