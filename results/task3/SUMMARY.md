# Task 3 Summary: District-First vs. Citywide Ranking (Toulouse 2024)

## Methodology
We compare three greedy allocation rules under the €8,000,000 total budget across 183 projects, 20 districts, and 7,260 approval ballots (up to 3 approvals each):
1. **Citywide Greedy:** Ranks all 183 projects globally by votes (tie-breaking by lower cost, then project ID).
2. **District-First (Strict 400k):** Splits the €8M budget equally across the 20 districts (€400,000 each) and runs greedy independently per district.
3. **District-First + Rollover:** Runs District-First (400k) and reallocates unspent district funds into a second global greedy pass.

## Key Results
- **Budget & Project Count:** Citywide funds **72 projects** (€8,000,000; 14,885 approval votes). District-First funds **107 projects** (€7,319,910; 15,115 votes) because lower-cost neighborhood projects fit within district caps, leaving **€680,090 unspent**. Rollover funds **114 projects** (€7,999,910; 16,463 votes).
- **District Winners & Losers:** Under Citywide Greedy, high-turnout districts receive up to €877k (District 9 - Trois Cocus/Borderouge) and €791k (District 8 - Minimes), while **Districts 4 (Lapujade/Bonnefoy) and 17 (Mirail-Université/Reynerie)** receive **€0** and District 15 receives €1,000. District-First guarantees positive funding in all 20 districts (max gain +€400k in District 17; max loss -€504.5k in District 9). No single project exceeds €400k, so cap feasibility does not exclude any proposal.
- **Voter Impact (7,260 ballots):** Average voter utility rises slightly from **2.05** (Citywide) to **2.08** (District-First) and **2.27** (Rollover). Voters with at least one funded project increase from **94.49%** to **97.08%** (and **98.86%** with rollover). Under strict District-First, gains and losses are nearly balanced (**2,179 gain vs. 2,175 lose, 2,906 tie**), whereas Rollover yields a clear net gain (**2,410 gain vs. 1,401 lose**).
