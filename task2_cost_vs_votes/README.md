# Task 2 · Project cost vs votes

**Research question:** How does project cost influence voter preferences?

**Data:** Toulouse participatory budget 2024 (`data/France_Toulouse_2024.pb`, Pabulib):
183 projects (250 € to 250,000 €), 7,260 voters who each approved exactly 3 projects, budget 8 M€.

## How to run

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python task2_cost_vs_votes/01_check_data.py
python task2_cost_vs_votes/02_correlation.py
python task2_cost_vs_votes/03_cost_bands.py
python task2_cost_vs_votes/04_regression.py
python task2_cost_vs_votes/05_voter_choices.py
```

Figures are saved in `figures/` and tables in `results/`.

| Script | What it does |
|---|---|
| `pb_loader.py` | Reads the `.pb` file into three tables (meta, projects, votes) |
| `01_check_data.py` | Checks the data matches the file's own metadata |
| `02_correlation.py` | Correlation between cost and votes + scatter plot |
| `03_cost_bands.py` | Votes and votes per euro by cost band |
| `04_regression.py` | Effect of cost controlling for category and district |
| `05_voter_choices.py` | Do voters pick big projects more than random picking would? |

## Results

### 1. Expensive projects get somewhat more votes
Spearman correlation between cost and votes: **ρ = 0.27 (p < 0.001)**. The link is positive and significant, but weak.
The most voted project costs only 12,000 € (590 votes).

![Cost vs votes](figures/02_cost_vs_votes.png)

### 2. Big projects get more votes, small projects get far more votes per euro

| Cost band | Projects | Mean votes | Votes per 1,000 € (median) |
|---|---|---|---|
| ≤ 10k | 44 | 100 | 21.3 |
| 10–50k | 52 | 101 | 2.0 |
| 50–150k | 44 | 116 | 1.0 |
| 150–250k | 16 | 131 | 0.5 |
| 250k (cap) | 27 | 181 | 0.7 |

Projects at the 250k cap get **1.8×** the votes of projects under 50k (Kruskal-Wallis p = 0.0025),
but per euro, projects of 10k or less get about **30× more** support.

![Cost bands](figures/03_cost_bands.png)

### 3. The effect of cost holds after controlling for category and district, but district matters far more
Regression `log(votes) ~ log(cost) + category + district` (183 projects):

| Model | Effect of doubling the cost | R² |
|---|---|---|
| Cost only | +8 % votes (p = 0.001) | 0.06 |
| Category only | – | 0.09 |
| District only | – | 0.24 |
| Cost + category + district | **+8 % votes (p = 0.001)** | 0.34 |

- The cost effect stays the same once category and district are controlled, and the correlation is positive inside **16 of 20 districts**.
- But cost alone explains only **6 %** of the differences in votes, while the **district explains 24 %**: *where* a project is matters about four times more than *how much* it costs.

![What explains votes](figures/04_what_explains_votes.png)

### 4. Voters pick big projects more often than chance
- The average project voters picked costs **110,753 €**, compared with **92,010 €** for the average project offered (median 80,000 € vs 50,000 €).
- Ballots contain **0.96** projects above 150k € on average, against **0.70** if voters picked at random (**+36 %**, chi-square p < 0.001).
- **54 %** of ballots include at least one project at the 250k cap.

![Big projects per ballot](figures/05_big_projects_per_ballot.png)

## Answer

**Project cost has a real but modest positive influence on voter preferences.**
More expensive projects receive more votes (doubling the cost goes with about +8 % votes), and voters
pick big projects more often than chance. The effect holds after accounting for category and district.
However, cost explains only a small part of the differences between projects: the district a project
belongs to matters about four times more. And measured per euro, small projects are by far the most popular.

## Limitations
- This is a **correlation, not causation**: big projects may be more visible, more ambitious or better promoted. The data has no descriptions or campaign information.
- Costs are the city's **estimates**, and capped at 250,000 € (27 projects sit exactly at the cap).
- Voters approve exactly 3 projects; we don't know their order of preference or why they chose them.
- The "random picking" benchmark is a simple reference: it does not model that voters mostly choose projects in their own neighbourhood.