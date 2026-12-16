"""Shared Toulouse 2024 data preparation. Run python clean_data.py to rebuild the CSVs."""

from pathlib import Path

import numpy as np
import pandas as pd

from read_pb import PBData, read_pb

DATA_DIR = Path(__file__).resolve().parent / "data"
RAW_PATH = DATA_DIR / "raw" / "France_Toulouse_2024.pb"
TRANSLATIONS = DATA_DIR / "project_translations_en.csv"


def _metadata(raw):
    meta = {key.strip(): value.strip() for key, value in raw.items()}
    if "" in meta or len(meta) != len(raw):
        raise ValueError("Empty or duplicate metadata keys after trimming whitespace")
    required = {"num_projects", "num_votes", "budget", "min_length", "max_length",
                "vote_type", "currency", "date_begin", "date_end"}
    missing = sorted(key for key in required if not meta.get(key))
    if missing:
        raise ValueError(f"Missing election settings {missing}")
    if meta["vote_type"] != "approval" or meta["currency"] != "EUR":
        raise ValueError("Expected approval ballots and prices in euros")
    budget = float(meta["budget"])
    dates = pd.to_datetime([meta["date_begin"], meta["date_end"]], format="%d.%m.%Y")
    if not np.isfinite(budget) or budget <= 0 or dates.isna().any() or dates[0] > dates[1]:
        raise ValueError("Invalid budget or election dates")
    if int(meta["num_votes"]) <= 0 or not (
        1 <= int(meta["min_length"]) <= int(meta["max_length"]) <= int(meta["num_projects"])
    ):
        raise ValueError("Inconsistent ballot or project limits")
    return meta


def clean_projects(raw):
    """Normalise whitespace and numeric fields without modifying the source table."""
    projects = raw.copy()
    for field in ["project_id", "name", "category", "district", "cost", "votes"]:
        projects[field] = projects[field].str.strip()
    for field in ["name", "category", "district"]:
        projects[field] = projects[field].str.replace(r"\s+", " ", regex=True)
    for field in ["cost", "votes"]:
        projects[field] = pd.to_numeric(projects[field], errors="coerce")
    number = projects["district"].str.extract(r"^([1-9][0-9]*) - \S.*$", expand=False)
    projects["district_number"] = pd.to_numeric(number, errors="coerce")
    return projects


def clean_ballots(raw):
    """Preserve empty choices for validation and keep identical ballots from different voters."""
    ballots = raw.copy()
    ballots["voter_id"] = ballots["voter_id"].str.strip()
    ballots["project_ids"] = ballots["vote"].map(lambda vote: [x.strip() for x in vote.split(",")])
    ballots["vote"] = ballots["project_ids"].str.join(",").astype(str)
    ballots["ballot_size"] = ballots["project_ids"].map(len)
    return ballots


def _selections(ballots):
    return (ballots[["voter_id", "project_ids"]].explode("project_ids", ignore_index=True)
            .rename(columns={"project_ids": "project_id"}))


def _recount(projects, approvals):
    counts = approvals["project_id"].value_counts()
    return projects["project_id"].map(counts).fillna(0).astype(int)


def validate_data(data):
    """Return the audit table, or raise with failed checks and sample IDs."""
    meta = _metadata(data.meta)
    projects, ballots = data.projects, data.votes
    approvals = _selections(ballots)
    pid, vid = projects["project_id"], ballots["voter_id"]
    cost, votes = projects["cost"], projects["votes"]
    districts = projects["district_number"]
    results = []

    def check(label, invalid, identifiers):
        failed = identifiers[invalid.fillna(True)]
        results.append([label, len(failed), ", ".join(failed.head(3).astype(str))])

    check("Project ID present", pid.eq(""), pid)
    check("Project ID unique", pid.duplicated(keep=False), pid)
    check("Voter ID present", vid.eq(""), vid)
    check("Voter ID unique", vid.duplicated(keep=False), vid)
    check("Project labels complete", projects[["name", "category", "district"]].eq("").any(axis=1), pid)
    check("Valid district number and name", districts.isna(), pid)
    labels = projects.groupby("district_number")["district"].transform("nunique")
    check("One label per district number", labels.gt(1), pid)
    check("Finite nonnegative cost", ~np.isfinite(cost) | cost.lt(0), pid)
    check("Whole approval count within bounds", ~votes.between(0, len(ballots)) | votes.mod(1).ne(0), pid)
    sizes = ballots["project_ids"].map(len)
    check("Ballot size within limits", ~sizes.between(int(meta["min_length"]), int(meta["max_length"]))
          | sizes.ne(ballots["ballot_size"]), vid)
    check("No repeated choices", ballots["project_ids"].map(lambda ids: len(ids) != len(set(ids))), vid)
    check("No empty choices", approvals["project_id"].eq(""), approvals["voter_id"])
    check("All selected projects exist", ~approvals["project_id"].isin(pid), approvals["voter_id"])
    scores = _recount(projects, approvals)
    check("Reported score matches recount", votes.ne(scores) | projects["approvals"].ne(scores), pid)

    for label, observed, expected in [
        ("Project count", len(projects), int(meta["num_projects"])),
        ("Ballot count", len(ballots), int(meta["num_votes"])),
        ("Total approvals", len(approvals), votes.sum()),
    ]:
        mismatch = observed != expected
        results.append([label, int(mismatch), f"Observed {observed}, expected {expected}" if mismatch else ""])

    report = pd.DataFrame(results, columns=["Check", "Failures", "Example IDs or totals"])
    report["Passed"] = report["Failures"].eq(0)
    failed = report.loc[~report["Passed"]]
    if not failed.empty:
        raise ValueError("Data validation failed\n" + failed.to_string(index=False))
    return report


def add_translations(projects, path=TRANSLATIONS):
    """Check the French title and category as well as each project ID."""
    labels = pd.read_csv(path, dtype=str, keep_default_na=False)
    categories = labels[["category", "category_en"]].drop_duplicates()
    if not categories["category"].is_unique or not categories["category_en"].is_unique:
        raise ValueError("Each French category must have a distinct English equivalent")
    if not labels["project_id"].is_unique:
        raise ValueError("Duplicate translation IDs")
    translated = projects.merge(labels, on=["project_id", "name", "category"], how="left", validate="1:1")
    for field in ["name_en", "category_en"]:
        missing = translated[field].fillna("").str.strip().eq("")
        if missing.any():
            raise ValueError(f"Missing or outdated {field} for {translated.loc[missing, 'project_id'].tolist()}")
    return translated


def _prepare(raw, translations):
    projects = clean_projects(raw.projects)
    ballots = clean_ballots(raw.votes)
    projects["approvals"] = _recount(projects, _selections(ballots))
    data = PBData(_metadata(raw.meta), projects, ballots)
    report = validate_data(data)
    projects[["votes", "district_number"]] = projects[["votes", "district_number"]].astype(int)
    projects["approval_pct"] = 100 * projects["approvals"] / len(ballots)
    data.projects = add_translations(projects, translations)
    return data, report


def load_clean_data(path=RAW_PATH, translations=TRANSLATIONS):
    """Prepare a fresh PBData object directly from the raw file, without writing files."""
    data, _ = _prepare(read_pb(path), translations)
    return data


def build_approval_matrix(data):
    """Rows follow ballot order. Columns follow project order, including zero scores."""
    selections = _selections(data.votes)
    projects = data.projects.set_index("project_id")
    ballots = data.votes.set_index("voter_id")
    matrix = pd.crosstab(selections["voter_id"], selections["project_id"]).reindex(
        index=ballots.index, columns=projects.index, fill_value=0
    )
    if not (matrix.isin([0, 1]).all().all()
            and matrix.sum(axis=1).eq(ballots["ballot_size"]).all()
            and matrix.sum(axis=0).eq(projects["approvals"]).all()):
        raise ValueError("Approval matrix disagrees with ballots or project scores")
    return matrix


def _changes(raw, data):
    changes = []
    for original, cleaned, key, fields in [
        (raw.projects, data.projects, "project_id", ["project_id", "name", "category", "district"]),
        (raw.votes, data.votes, "voter_id", ["voter_id", "vote"]),
    ]:
        for field in fields:
            for i in original.index[original[field].ne(cleaned[field])]:
                changes.append([key, original.at[i, key], field, original.at[i, field], cleaned.at[i, field]])
    return pd.DataFrame(changes, columns=["key", "id", "field", "before", "after"])


def export_clean_data(path=RAW_PATH, translations=TRANSLATIONS, data_dir=DATA_DIR):
    """Rebuild the five shared tables and two reports after all checks pass."""
    raw = read_pb(path)
    data, report = _prepare(raw, translations)
    matrix = build_approval_matrix(data)
    cleaned, reports = Path(data_dir) / "cleaned", Path(data_dir) / "reports"
    tables = {
        cleaned / "metadata.csv": pd.DataFrame(data.meta.items(), columns=["key", "value"]),
        cleaned / "projects.csv": data.projects,
        cleaned / "ballots.csv": data.votes[["voter_id", "vote", "ballot_size"]],
        cleaned / "approvals.csv": _selections(data.votes),
        cleaned / "approval_matrix.csv": matrix.reset_index(),
        reports / "changes.csv": _changes(raw, data),
        reports / "validation.csv": report,
    }
    for destination, frame in tables.items():
        destination.parent.mkdir(exist_ok=True, parents=True)
        frame.to_csv(destination, index=False, encoding="utf-8")
    return data


def load_cleaned_csvs(data_dir=DATA_DIR):
    """Read the shared snapshot as (projects, ballots, approvals, X, metadata)."""
    folder = Path(data_dir) / "cleaned"
    projects = pd.read_csv(folder / "projects.csv", dtype={"project_id": str}, keep_default_na=False)
    ballots = pd.read_csv(folder / "ballots.csv", dtype={"voter_id": str, "vote": str}, keep_default_na=False)
    ballots.insert(2, "project_ids", ballots["vote"].str.split(","))
    approvals = pd.read_csv(folder / "approvals.csv", dtype=str, keep_default_na=False)
    settings = pd.read_csv(folder / "metadata.csv", dtype=str, keep_default_na=False)
    if settings["key"].duplicated().any():
        raise ValueError("Duplicate metadata keys in metadata.csv")
    metadata = dict(zip(settings["key"], settings["value"]))
    matrix = pd.read_csv(folder / "approval_matrix.csv", dtype={"voter_id": str}).set_index("voter_id")
    matrix.columns.name = "project_id"

    # Detect mixed snapshots, including swaps that preserve all project totals.
    data = PBData(metadata, projects, ballots)
    validate_data(data)
    if not approvals.equals(_selections(ballots)) or not matrix.equals(build_approval_matrix(data)):
        raise ValueError("Inconsistent CSVs. Regenerate them with python clean_data.py")
    return projects, ballots, approvals, matrix, metadata


def load_reports(data_dir=DATA_DIR):
    """Read the last successful validation and text change reports."""
    folder = Path(data_dir) / "reports"
    validation = pd.read_csv(folder / "validation.csv", keep_default_na=False)
    changes = pd.read_csv(folder / "changes.csv", dtype=str, keep_default_na=False)
    return validation, changes


if __name__ == "__main__":
    data = export_clean_data()
    print(f"Exported {len(data.projects):,} projects, {len(data.votes):,} ballots and "
          f"{data.projects['approvals'].sum():,} approvals to {DATA_DIR}")
