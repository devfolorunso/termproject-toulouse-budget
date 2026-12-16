import csv
from pathlib import Path
import pandas as pd


def load_pb_file(
    filepath: str | Path = Path(__file__).resolve().parents[1] / "data" / "raw" / "France_Toulouse_2024.pb",
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Carga un archivo .pb de Pabulib y devuelve (meta, projects_df, votes_df)."""
    lines = Path(filepath).read_text(encoding="utf-8").splitlines()

    idx_meta = lines.index("META")
    idx_projects = lines.index("PROJECTS")
    idx_votes = lines.index("VOTES")

    meta_lines = [l for l in lines[idx_meta + 1 : idx_projects] if l.strip()]
    project_lines = [l for l in lines[idx_projects + 1 : idx_votes] if l.strip()]
    vote_lines = [l for l in lines[idx_votes + 1 :] if l.strip()]

    meta = {}
    int_keys = {"num_projects", "num_votes", "budget", "min_length", "max_length"}
    for key, val in csv.reader(meta_lines[1:], delimiter=";"):
        meta[key] = int(val) if key in int_keys else val

    projects_rows = []
    for row in csv.DictReader(project_lines, delimiter=";"):
        projects_rows.append(
            {
                "project_id": int(row["project_id"]),
                "cost": float(row["cost"]),
                "votes": int(row["votes"]),
                "name": row["name"],
                "category": row.get("category", ""),
                "district": row.get("district", ""),
            }
        )
    projects_df = pd.DataFrame(projects_rows)

    votes_rows = []
    for row in csv.DictReader(vote_lines, delimiter=";"):
        selected = [int(pid) for pid in row["vote"].split(",") if pid.strip()]
        votes_rows.append(
            {
                "voter_id": int(row["voter_id"]),
                "vote": selected,
                "num_selected": len(selected),
            }
        )
    votes_df = pd.DataFrame(votes_rows)

    return meta, projects_df, votes_df


if __name__ == "__main__":
    meta, projects, votes = load_pb_file()
    print(f"Instancia: {meta['description']} ({meta['instance']})")
    print(f"Presupuesto: {meta['budget']:,} {meta['currency']}")
    print(f"Proyectos cargados: {len(projects)} / {meta['num_projects']}")
    print(f"Votos cargados: {len(votes)} / {meta['num_votes']}")
