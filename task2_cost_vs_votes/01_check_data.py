"""Step 1: load the dataset and check that it matches what the file says."""
from collections import Counter

from pb_loader import load_pb

meta, projects, votes = load_pb()
budget = float(meta["budget"])

print("=== META ===")
for key in ["unit", "instance", "budget", "num_projects", "num_votes", "vote_type", "max_length", "rule"]:
    print(f"{key:13s} {meta[key]}")

print("\n=== CHECKS ===")
print(f"Projects loaded: {len(projects)}  (META says {meta['num_projects']})")
print(f"Voters loaded:   {len(votes)}  (META says {meta['num_votes']})")

# The 'votes' column of each project should equal how many ballots contain it
counted = Counter(p for ballot in votes["ballot"] for p in ballot)
mismatches = (projects["project_id"].map(counted) != projects["votes"]).sum()
print(f"Projects whose vote count doesn't match the ballots: {mismatches}")
print(f"Projects per ballot: {dict(Counter(votes['ballot'].map(len)))}")

print("\n=== PROJECTS ===")
print(f"Cost: min {projects.cost.min():,.0f} € | median {projects.cost.median():,.0f} € | max {projects.cost.max():,.0f} €")
print(f"Total cost of all projects: {projects.cost.sum():,.0f} € = {projects.cost.sum() / budget:.1f}x the budget")
print(f"Votes: min {projects.votes.min()} | median {projects.votes.median():.0f} | max {projects.votes.max()}")
print(f"Categories: {projects.category.nunique()} | Districts: {projects.district_n.nunique()}")
print("\nProjects per category:")
print(projects["category"].value_counts().to_string())