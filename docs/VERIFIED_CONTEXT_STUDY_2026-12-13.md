# Verified context study — 2026-12-13

Evidence: GitHub Actions run 49072678841, job 150949631812. Context tests and historical context study steps passed. 6,690 team-game observations and pace rows.

## Conditional quarterback study
The same matched observations are compared for prior individual QB EPA and team dropback EPA. Dominant passer identification is retrospective, requires at least 60% of team dropbacks, and previous QB is previous qualifying observation. Prior individual history requires at least 30 observed dropbacks. This is not a verified historical starter-change prediction.

| Sample | n | Target | Individual QB rho | Team rho |
|---|---:|---|---:|---:|
| All | 6240 | Next dropback EPA | .2270 | .2231 |
| All | 6240 | Points | .2290 | .2293 |
| Changed | 576 | Next dropback EPA | .2465 | .1263 |
| Changed | 576 | Points | .2064 | .1314 |
| Unchanged | 5664 | Next dropback EPA | .2176 | .2219 |
| Unchanged | 5664 | Points | .2211 | .2254 |

Interpretation: quarterback identity is promising especially when personnel changes. This does not imply an optimal blend weight, statistical significance, causal effect or improved live accuracy. Research must next compare fixed blends on matched chronological folds and confirm with timestamped pregame starters.

## Pace study
| Prior eight-game metric | Future target | rho | n |
|---|---|---:|---:|
| Neutral clock interval | Regulation scrimmage snaps | -.1427 | 6645 |
| Regulation scrimmage snaps | Regulation scrimmage snaps | .1300 | 6626 |
| Scrimmage drives | Scrimmage drives | .1764 | 6626 |
| Opponent drives allowed | Scrimmage drives | .1699 | 6626 |
| Measured clock interval | Measured clock interval | .2600 | 6658 |
| Neutral clock interval | Neutral clock interval | .2976 | 6640 |
| Dropback rate | Dropback rate | .2196 | 6658 |
| Opponent dropback rate allowed | Dropback rate | .1294 | 6658 |

Elapsed game-clock intervals are measured only between consecutive eligible same-drive same-quarter source records, not wall time or official possession time. Scrimmage drive counts exclude possessions without eligible scrimmage plays. These correlations are modest; forecasting full-game pace requires both teams and game script. 

## Next tests
The committed family comparison evaluates core, situational, FTN tactical and pace feature families using one row per game, matched test rows and fixed chronological folds. Structural null and FTN category distribution audit also committed. No production model promoted. 
