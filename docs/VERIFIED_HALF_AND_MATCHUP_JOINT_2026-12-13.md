# Verified half-boundary accounting and matchup-joint experiment

Workflow 49077659506, job 150965278500 passed. All 1,809 completed regular season games (2020–26), 3,618 regulation halves, regulation + overtime scoring reconciled to final scores. No half clock-order violations, no empty halves, six pre-snap cumulative score discrepancies (2020–21 only). Elapsed-time partition is telescoping by construction, not independent clock validation. Overtime scoring is accounted separately, not modeled.

| Season | Candidate starts evaluated for terminal probability | Clock log loss | Clock + field/lead context log loss |
|---|---:|---:|---:|
| 2023 | 5992 | .10760468 | .10369911 |
| 2024 | 5795 | .11530177 | .11171049 |
| 2025 | 5667 | .11489933 | .10928689 |
| 2026 | 4196 | .12448190 | .11956891 |

Brier also improved each year; no paired uncertainty computed in this study. Terminal label means last observed candidate start in the half, not necessarily source drive result "End of half." Calibration remains imperfect: 2026 context predicted .08756 versus .09247 observed. Candidate starts are not guaranteed official possession boundaries. Example 2026: 7 points before first candidate in one opening interval, 237 points over 70 scoring terminal intervals, 77 overtime points. These cannot be silently discarded.

## New experiment
Reuses verified half artifacts. Compare continuous state-conditioned historical joint donors to a shrunk mixture of same-team offense and opposing-team defense donors. Prior three seasons + earlier weeks only. Positive continuation elapsed cannot exceed exact remaining clock; terminal elapsed equals remaining clock. No independent manipulation of other tuple elements. Both variants share feasibility mask; fixed context kernel and shrinkage. Compare energy, compound event Brier, terminal Brier on matched observations with game bootstrap. Need to inspect coverage and exclusion bias. Exact clock feasibility does not establish full NFL rule feasibility (including untimed downs), snap counts, score/field compatibility, or valid kickoff/OT handling. Not opponent-adjusted strength, no personnel effects, no full game or pregame forecasts. Validation pending; production unchanged.
