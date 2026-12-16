# Verified quarterback attribution and charting comparability

Workflow 49075294458, job 150957798245 completed successfully.

## QB identification
2020–2026 qualifying regulation dropbacks: 134,780 total. Passer IDs alone miss most scrambles; use the rusher ID on explicitly flagged scrambles only. Combined assignment covers every qualifying dropback in all seven seasons with zero conflicting IDs. This is identifier coverage, not independent identity verification. Original fact-table QB role still uses passer ID; the corrected attribution is presently in the dedicated QB research layer and needs integration/versioning before relying on the older player fact tables for scramble-sensitive forecasts.

## Conditional personnel results
Actual dominant QB >=60% of team dropbacks is retrospective. Changed group versus team baseline:
| Year | Team-games | Target | Team MAE | Actual-QB conditional MAE |
|---|---:|---|---:|---:|
| 2025 | 74 | EPA | .233527 | .229864 |
| 2025 | 74 | Scramble rate | .039946 | .038269 |
| 2025 | 74 | Sack rate | .040365 | .041394 |
| 2025 | 74 | Target depth | 1.729081 | 1.735786 |
| 2026 | 51 | EPA | .214223 | .213166 |
| 2026 | 51 | Scramble rate | .044460 | .039378 |
| 2026 | 51 | Sack rate | .043634 | .043499 |
| 2026 | 51 | Target depth | 1.989678 | 1.884594 |

Mixed, modest EPA gains; scramble-rate improvement in both samples. No paired uncertainty computed here; no deployment claim. Previous QB proxy not consistently worse or better than actual dominant QB condition. Player histories still confounded by team/system.

## Heavy box drift
2023 raw 20.37%; 2024 raw 9.68%. With 2023 down/distance/score/shotgun mix among strata with >=30 records per compared year, 2023 19.77%, 2024 9.06%, 2025 7.57%, 2026 6.35%. Matched 2023 baseline weight coverage 99.20%, 99.38%, 95.90% respectively. Different common support in each year; no causal conclusion. Residual shift survives these controls; additional personnel, formation, charting definitions and genuine football changes remain possible. Do not pool eras indiscriminately.

## Next personnel study
Depth chart dt is source load timestamp; injury date_modified is update timestamp per nflverse dictionaries. Test prior depth-chart candidates at 24h and 1h before kickoff, reject charts older than seven days and ambiguous top ranks, use only timestamp-qualified injury statuses, no untimestamped weekly roster as historical input. Unknown injury status remains unknown. Compare top candidate/top two coverage and agreement with retrospective dominant QB, paired against previous-game proxy. No guarantee historical revision retention or verified starting status. New workflow and tests committed; not yet validated. Production unchanged.
