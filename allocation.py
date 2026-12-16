"""Allocation rules for Toulouse. Each rule returns a list of project IDs."""

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix, eye, hstack, vstack


def _check(projects, budget):
    if not np.isfinite(budget) or budget < 0:
        raise ValueError("The budget must be finite and nonnegative.")
    if projects["project_id"].isna().any() or not projects["project_id"].is_unique:
        raise ValueError("Expected one row per project ID.")
    values = projects[["cost", "approvals"]].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Costs and approval scores must be finite and nonnegative.")


def _fill(ranking, budget):
    """Scan once, skipping any project that no longer fits."""
    funded = []
    for project in ranking.itertuples():
        if project.cost <= budget:
            funded.append(project.project_id)
            budget -= project.cost
    return funded


def greedy_approval(projects, budget):
    """Rank by approval count, then by ascending project ID."""
    _check(projects, budget)
    ranking = projects.sort_values(["approvals", "project_id"], ascending=[False, True])
    return _fill(ranking, budget)


def greedy_cost_efficiency(projects, budget):
    """Rank by approvals per euro. Include free projects first."""
    _check(projects, budget)
    cost = projects["cost"]
    ratio = (projects["approvals"] / cost.where(cost > 0)).fillna(np.inf)
    ranking = projects.assign(ratio=ratio).sort_values(
        ["ratio", "project_id"], ascending=[False, True]
    )
    return _fill(ranking, budget)


def optimal_knapsack(projects, budget):
    """Return a proven maximum of total approvals under the spending limit."""
    _check(projects, budget)
    # SciPy minimizes, so negate the number of approvals.
    result = milp(
        c=-projects["approvals"].to_numpy(dtype=float),
        integrality=1,
        bounds=Bounds(0, 1),
        constraints=LinearConstraint(projects["cost"].to_numpy(), ub=budget),
        options={"mip_rel_gap": 0.0},
    )
    if not result.success:
        raise RuntimeError(result.message)
    return projects.loc[result.x > 0.5, "project_id"].tolist()


def district_first_greedy(projects, budget):
    """Fund each district's leader, then use approval order citywide."""
    _check(projects, budget)
    if projects["district_number"].isna().any():
        raise ValueError("Every project needs a district.")
    ranking = projects.sort_values(["approvals", "project_id"], ascending=[False, True])
    leaders = ranking.drop_duplicates("district_number")
    remaining = budget - leaders["cost"].sum()
    if remaining < 0:
        raise ValueError("The budget cannot fund all district leaders.")
    citywide = ranking[~ranking["project_id"].isin(leaders["project_id"])]
    return leaders["project_id"].tolist() + _fill(citywide, remaining)


def maximum_coverage(projects, budget, X, *, node_limit=None, return_info=False):
    """Maximize distinct represented ballots. By default require a proof of optimality."""
    _check(projects, budget)
    votes = X.loc[:, projects["project_id"]]
    if not votes.index.is_unique or not votes.isin([0, 1]).all().all():
        raise ValueError("Expected one binary row per ballot.")

    # Identical ballots share a coverage indicator but keep their full weight.
    patterns, weights = np.unique(votes.to_numpy(), axis=0, return_counts=True)
    groups, count = patterns.shape
    # Variables are [funded projects x, represented ballot patterns y].
    cost_row = np.r_[projects["cost"] / 1000, np.zeros(groups)].reshape(1, -1)
    links = hstack([-csr_matrix(patterns), eye(groups)])  # y - Xx <= 0
    constraints = LinearConstraint(
        vstack([cost_row, links]), ub=np.r_[budget / 1000, np.zeros(groups)]
    )
    options = {"mip_rel_gap": 0.0}
    if node_limit is not None:
        options["node_limit"] = node_limit
    result = milp(
        c=-np.r_[np.zeros(count), weights],
        integrality=1,
        bounds=Bounds(0, 1), constraints=constraints, options=options,
    )
    if result.x is None or (not result.success and node_limit is None):
        raise RuntimeError(result.message)
    funded = projects.loc[result.x[:count] > 0.5, "project_id"].tolist()
    reached = int(votes[funded].any(axis=1).sum())
    # Negate the minimization bound to obtain an upper bound on voters reached.
    upper = min(len(votes), int(np.floor(-result.mip_dual_bound + 1e-6)))
    if reached > upper or reached < round(-result.fun):
        raise RuntimeError("The coverage certificate disagrees with the ballot recount.")
    info = {"covered": reached, "upper_bound": upper, "proven": reached == upper,
            "nodes": result.mip_node_count, "status": result.message}
    if not return_info and not info["proven"]:
        raise RuntimeError("Use return_info=True to inspect the unproven solution.")
    return (funded, info) if return_info else funded


def evaluate_allocation(projects, budget, X, funded):
    """Check feasibility and recompute results from the selected project IDs."""
    _check(projects, budget)
    if len(set(funded)) != len(funded):
        raise ValueError("A project was selected more than once.")
    selected = projects.set_index("project_id").loc[funded]
    spent = selected["cost"].sum()
    if spent > budget:
        raise ValueError("The allocation exceeds the budget.")
    counts = X[funded].sum(axis=1)
    if counts.sum() != selected["approvals"].sum():
        raise ValueError("Project scores disagree with the ballot matrix.")
    return {
        "Projects": len(selected), "Spent (€)": spent, "Unspent (€)": budget - spent,
        "Approvals": int(counts.sum()), "Ballots reached": int(counts.gt(0).sum()),
        "Coverage (%)": 100 * counts.gt(0).mean(),
        "Districts": selected["district_number"].nunique(),
    }
