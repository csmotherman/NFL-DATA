# Verified drive and adjusted-profile foundation — 2026-12-13

Evidence: GitHub Actions run 49073163024, job 150951145468, success.

## Score-event audit
All 3,345 regular-season completed games (2014–2026 sample) reconcile using explicit pre/post possession-relative scoring deltas mapped to the home/away teams. Zero unknown scoring flags and zero negative deltas. This is stronger than comparing the maximum pre-play scoreboard to the schedule, but remains within-source reconciliation.

## Candidate possession audit
74,209 candidate drives; 73,861 pass initial eligibility checks (99.531%). 348 are quarantined by the combined criteria, with 78 mixed-offense drives and 272 metadata-conflict drives (some overlap). Zero scrimmage plays missing a drive ID. All candidate rows have parseable reported possession duration; this does not independently establish duration accuracy.

2026 sample: 4,227 candidate drives, 4,210 eligible, 17 conflicts, zero mixed-offense drives.
| Source outcome | Candidate count |
|---|---:|
| Punt | 1474 |
| Touchdown | 947 |
| Field goal | 696 |
| Turnover | 442 |
| End of half | 285 |
| Turnover on downs | 227 |
| Missed field goal | 122 |
| Opp touchdown | 26 |
| Safety | 8 |

Never equate source drive result with points scored by the offense without validating scorer identity. Core offensive points exclude conversion points; use the separate event ledger for actual scoring. A candidate drive is not guaranteed to be an official possession. Quarantine conflicts, inspect score attribution and transitions, distinguish overtime and halftime and quantify coverage before building a drive simulator.

## Opponent-adjusted profiles
The same run built 135,424 weekly team-side-split rating records across 12 specs; 134,057 have observed adjusted ratings (minimum 30 opportunities). Additive weighted ridge, prior-season weight .2, current season 1. Historical cutoffs use earlier dates and weeks. These are descriptive estimates and not verified forecast improvements. No personnel correction or causal adjustment for play selection.

## Count semantics
Run 49073527049 passed. Across 6,690 team-games, excluding spikes or aborted plays made passing-attempt reconciliation worse (962 original mismatches vs 1,518 without spikes, 1,028 without aborted plays). Excluding kneels or aborted plays similarly worsened carry reconciliation. 2026 lateral receiving yardage totals 195, exactly equal to the aggregate receiving-yard shortfall, not proof of player-level reconciliation. Separate conversion exclusion and lateral attribution candidates are being tested.

## Changes after the verified run
The drive audit now writes separate score-event Parquet tables and quarantined-drive CSVs, and fails if the scoring-event totals do not reconcile. These additional outputs need their own workflow verification. No simulator or production forecast changes.
