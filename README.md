# Toulouse 2024 participatory budget: greedy allocation and project cost

Term project on the Toulouse 2024 participatory budget (Pabulib file `France_Toulouse_2024.pb`):
183 projects in 20 districts, 7,260 ballots with 3 approvals each, and an €8M budget allocated with the greedy rule.

## Shared data for all four notebooks

Install the dependencies in a Python environment with `python -m pip install -r requirements.txt`. Run the notebooks from the repository root. Start with [main.ipynb](main.ipynb) for the cleaning report, explanations and charts. Each task notebook also runs independently.

| Notebook | Starting point |
|---|---|
| [task1_greedy.ipynb](task1_greedy.ipynb) | Approval ranking and budget |
| [task2_cost.ipynb](task2_cost.ipynb) | Cost correlation and category summaries |
| [task3_district.ipynb](task3_district.ipynb) | District totals and coverage |

Use the same import in any notebook at the repository root.

```python
from clean_data import load_cleaned_csvs

projects, ballots, approvals, X, metadata = load_cleaned_csvs()
budget = float(metadata["budget"])
```

Project and voter IDs are strings. The rows of `X` follow the ballot order and its columns follow the project order. For example, `X["263"].sum()` gives the approval score of project 263. The loader restores `ballots["project_ids"]` as lists and checks that the saved matrix and approval pairs agree with the ballots.

### Rebuild the tables

Run `python clean_data.py` from the repository root after changing the data, translations or cleaning rules. This reads the local [raw election](data/raw/France_Toulouse_2024.pb) and [translations](data/project_translations_en.csv). It checks the inputs and regenerates the seven files below. The notebooks only read these files.

| File | Contents |
|---|---|
| `data/cleaned/projects.csv` | One row per project with costs, scores, locations and bilingual labels |
| `data/cleaned/ballots.csv` | One row per voter with a comma-separated list of choices |
| `data/cleaned/approvals.csv` | One row per selection, keyed by voter ID and project ID |
| `data/cleaned/approval_matrix.csv` | Voter ID followed by one binary column per project |
| `data/cleaned/metadata.csv` | Election settings as key and value pairs |
| `data/reports/validation.csv` | Results of the 17 checks |
| `data/reports/changes.csv` | Original and cleaned field values |

For in-memory work with the raw election use `data = load_clean_data()` and `X = build_approval_matrix(data)` from [clean_data.py](clean_data.py). The returned `PBData` has `projects`, `votes` and `meta` attributes. Imports and reads do not trigger downloads or exports. To restore a missing raw file explicitly call `download_dataset()` from `get_dataset.py`.

**Research questions**

1. How efficient is the greedy algorithm in allocating the participatory budget?
2. How does project cost influence voter preferences?

The work is split into three independent tasks, one per group member, each on its own branch.

## Task 1 · Greedy vs optimal allocation
Branch: `task1-greedy-efficiency`

Compare the projects funded by the greedy rule with the best possible allocation under the same budget,
and measure how much voter support greedy leaves unfunded.

## Task 2 · Project cost vs votes
Branch: `task2-cost-vs-votes`

Measure how strongly a project's cost is linked to the number of votes it receives,
taking category and district into account.

## Task 3 · District-first vs citywide ranking
Branch: `task3-district-vs-citywide`

Compare funding each district first with funding from one citywide ranking,
and see which districts and voters gain or lose under each.

**Team:** _add names here_
