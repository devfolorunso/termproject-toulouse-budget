"""Read a Pabulib (.pb) file into pandas tables.

A .pb file has three sections:
    META      general facts (budget, number of voters, voting type...)
    PROJECTS  one row per project (id, cost, votes, name, category, district)
    VOTES     one row per voter (voter id, list of approved project ids)
"""
import io
from pathlib import Path

import pandas as pd

# Path to the dataset, relative to the repository root
DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "raw" / "France_Toulouse_2024.pb"

def load_pb(path=DATA_PATH):
    """Return (meta, projects, votes).

    meta      dict   e.g. meta["budget"] -> "8000000"
    projects  DataFrame with columns project_id, cost, votes, name, category,
              district, district_n (1-20), district_name (short name)
    votes     DataFrame with columns voter_id, vote (raw text), ballot (list of project ids)
    """
    sections, current = {}, None
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if line in ("META", "PROJECTS", "VOTES"):   # start of a new section
                current = line
                sections[current] = []
            elif line.strip():
                sections[current].append(line)

    def to_table(lines):
        return pd.read_csv(io.StringIO("\n".join(lines)), sep=";", dtype=str)

    # META: skip the "key;value" header, then build a dictionary
    meta = dict(row.split(";", 1) for row in sections["META"][1:])

    projects = to_table(sections["PROJECTS"])
    projects["cost"] = projects["cost"].astype(float)
    projects["votes"] = projects["votes"].astype(int)
    # "12 - Pont des Demoiselles / Ormeau / ..." -> 12 and "Pont des Demoiselles"
    projects["district_n"] = projects["district"].str.split(" - ").str[0].astype(int)
    projects["district_name"] = (projects["district"].str.split(" - ").str[1]
                                 .str.split(" / ").str[0])

    votes = to_table(sections["VOTES"])
    votes["ballot"] = votes["vote"].str.split(",")

    return meta, projects, votes