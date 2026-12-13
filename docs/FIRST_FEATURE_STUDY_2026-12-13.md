# First verified feature study — 2026-12-13

Evidence: Actions run 49072151270, job 150947961989 (success). All extraction and exploratory study steps passed. This is descriptive research, not out-of-sample model evaluation.

- 946,684 team/player metric fact rows across 2014–2026; all 6,690 team-game keys reconciled.
- 30 metric names and approximately 106 role/split combinations in the pre-FTN era; 42 names and 132 role/split combinations from 2022 onward.
- 112 team-level metric/split features; 1,498,560 historical feature-window observations (includes missing values).
- Prior 3/8-game denominator-weighted rates; only earlier kickoff dates and earlier weeks, current or previous season. Minimum 10 observed prior opportunities; same-metric comparisons additionally require 5 next-game observations.
- Raw associations are not independent across team-games or features. Different feature availability means rankings are not a matched-sample comparison.

## Observed eight-game history vs next-game statistic (Spearman rho)
| Feature | rho | Paired team-games |
|---|---:|---:|
| Motion rate | .6493 | 2530 |
| Shotgun rate | .6275 | 6658 |
| No-huddle rate | .4437 | 6658 |
| Expected completion probability | .4075 | 6656 |
| Pass rate over expected | .3853 | 6658 |
| RPO rate | .3802 | 2530 |

## Observed eight-game history vs next-game points
| Feature | rho | Paired team-games |
|---|---:|---:|
| Overall EPA/play | .2412 | 6658 |
| QB-attributed EPA | .2329 | 6658 |
| Dropback EPA | .2311 | 6658 |
| No-blitz dropback EPA | .2315 | 2530 |
| Non-RPO EPA | .2546 | 2530 |
| Expected dropback rate | -.2197 | 6658 |

Expected dropback rate is a historical model-derived state mix, not observed neutral play-calling preference. Trailing teams tend to encounter pass-favorable situations; the negative association does not establish that passing causes losing. Non-RPO EPA's higher raw correlation does not establish incremental value versus ordinary EPA; compare on identical charting-era games with controlled baselines.

## Tempo gap
Of the tested offensive rate features, the largest absolute association with next-game scrimmage volume was eight-game sack rate (rho -.0861; n=6658). This is weak. The initial study did not include explicit previous play counts, possessions, opponent allowed volume or elapsed clock intervals. Add these before concluding tempo is hard to forecast. Use actual game clock rather than treating play_clock as elapsed time. Separate regulation from overtime and count only eligible possessions when defining scrimmage drives.

## Next research module
football_context_research.py adds raw opponent-defense history, explicit prior regulation pace/volume, and conditional QB comparisons on common samples (actual dominant passer identified retrospectively; not a pregame injury or starter model). This has not yet passed live CI at the time of writing. It does not build a simulator or promote betting predictions.
