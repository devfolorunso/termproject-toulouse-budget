from pathlib import Path
import pandas as pd
import csv
from dataclasses import dataclass

@dataclass
class PBData:
    meta: dict
    projects: pd.DataFrame
    votes: pd.DataFrame

def read_pb(path) -> PBData:
    """Parse this sectioned PB text format, respecting CSV quoting."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path.resolve()}. Pass a valid path or run download_dataset().")
    sections = {}
    current = None
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for line_number, row in enumerate(csv.reader(handle, delimiter=";", strict=True), start=1):
            if not row or (len(row) == 1 and not row[0].strip()):
                continue
            if len(row) == 1 and row[0].strip() in {"META", "PROJECTS", "VOTES"}:
                current = row[0].strip()
                if current in sections:
                    raise ValueError(f"Duplicate section {current} at line {line_number}")
                sections[current] = []
            elif current is None:
                raise ValueError(f"Unexpected content before a section at line {line_number}")
            else:
                sections[current].append(row)
    missing = {"META", "PROJECTS", "VOTES"} - sections.keys()
    if missing:
        raise ValueError(f"Missing sections: {sorted(missing)}")
    required = {
        "META": {"key", "value"},
        "PROJECTS": {"project_id", "cost", "votes", "name", "category", "district"},
        "VOTES": {"voter_id", "vote"},
    }
    frames = {}
    for section, rows in sections.items():
        if not rows:
            raise ValueError(f"Empty section: {section}")
        header, *records = rows
        header = [field.strip() for field in header]
        missing_columns = required[section] - set(header)
        if missing_columns:
            raise ValueError(f"{section} is missing columns {sorted(missing_columns)}")
        if len(set(header)) != len(header):
            raise ValueError(f"Duplicate columns in {section}")
        if any(len(row) != len(header) for row in records):
            raise ValueError(f"Inconsistent column counts in {section}")
        frames[section] = pd.DataFrame(records, columns=header)
    meta = frames["META"]
    if meta["key"].duplicated().any():
        raise ValueError("Duplicate metadata keys")
    return PBData(
        meta=dict(zip(meta["key"], meta["value"])),
        projects=frames["PROJECTS"],
        votes=frames["VOTES"]
    )
