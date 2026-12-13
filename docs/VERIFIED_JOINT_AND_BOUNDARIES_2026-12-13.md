# Verified joint interval distributions and boundary research

Workflow 49077399488, job 150964446913 passed. Identical contextual donor sample marginals (64 draws), compare original joint tuples against independently permuted columns. Same-half eligible candidate starts only, prior three seasons, fixed scaling. Lower score is better.

| Season | Intervals | Joint energy | Independent energy | Joint compound Brier | Independent compound Brier |
|---|---:|---:|---:|---:|---:|
| 2023 | 5435 | .594905 | .615262 | .092332 | .095524 |
| 2024 | 5237 | .600940 | .620173 | .094945 | .099547 |
| 2025 | 5095 | .611303 | .629235 | .095148 | .100198 |
| 2026 | 3781 | .595415 | .615238 | .093062 | .097096 |

All eight paired game bootstrap intervals exclude zero. 19,548 held-out intervals; 321 same-offense subsequent starts. 2026 three intervals with scoring outside the original candidate and three with both teams scoring. Other fixed-drive IDs are common (1691/3781 in 2026); these are not proof of additional true offensive possessions. Score-state mismatch flags: four 2020, two 2021, zero 2022–26. Joint model excludes those and adjacent affected starts. No zero elapsed eligible intervals. Joint distributions are conditional on observed start state and existence of eligible next start; no team/player adjustment, terminal probability, pregame forecast or game simulation. A sampled historical tuple need not be feasible under a different exact clock/field position within a coarse bucket. No promotion.

## Regulation-half boundary work
New code constructs opening, continuation and terminal intervals, partitions scoring and source records by play-ID boundaries without bridging quarantined candidates, compares cumulative scoring to pre-snap scores and reconciles regulation plus separate OT points to final scores. Clock-order violations flagged; half elapsed clock telescopes by construction, not independent verification. Terminal prediction uses clock and field/lead state, not actual source outcome label. Candidate starts are source-defined, not official true possessions; no verified kickoff-receiver or overtime model. Workflow 49077659506 pending. Must verify before combining intervals, then address exact-clock feasibility, team-specific effects and full-game calibration. Production unchanged.
