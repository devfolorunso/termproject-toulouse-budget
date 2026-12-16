# Task 3 Summary: District-First vs. Citywide Ranking (Toulouse 2024)

## Methodology
Using the cleaned dataset (`clean_data.load_cleaned_csvs()`), we compare four greedy allocation rules under the €8,000,000 budget (183 projects, 20 districts, 7,260 ballots):
1. **Citywide Greedy:** Global ranking by approval votes (tie-break: lower cost, project ID).
2. **Top-1 per District + Citywide:** Funds the highest-voted project in each of the 20 districts first, then allocates the remaining budget via citywide greedy.
3. **District-Quota (400k/district):** Splits €8M equally across the 20 districts (€400,000 each) and runs greedy independently per district.
4. **District-Quota + Rollover:** Reallocates unspent funds from the €400k/district pass into a second global greedy pass.

*Note:* Project locations in ballots reflect voter preferences rather than confirmed voter residences; ballots without a majority district (3 votes across 3 districts) are grouped as `Cross-district (no majority)`.
