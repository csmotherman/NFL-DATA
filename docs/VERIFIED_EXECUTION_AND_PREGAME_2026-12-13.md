# Verified execution windows, QB availability, and pregame integration

## Completed
- QB candidate workflow 49075932073 success. Timestamped depth charts only in 2025–26, no qualified injury timestamps in these seasons. At 1h before kickoff, 480/534 (2025) and 354/383 (2026) top candidates match retrospective dominant passer; top two 530/534 and 379/383. Among changed-QB games 46/74 and 31/51 top candidate matches, 71/74 and 47/51 top two. Actual dominant actor is not official starter; no injury-adjusted accuracy claim. Older depth schemas explicitly unsupported. Retained source timestamps are not a complete live archive.
- Full v1.2 inventory workflow 49075691986 passed, including shared QB attribution, revised facts, historical comparisons, and adjusted ratings.
- Execution workflow 49076209681 passed. Sixteen-game receiver histories improve conditional catch log loss, EPA MSE and receiving-yards MSE vs state+unit baseline in all four 2023–26 folds; paired game bootstrap intervals exclude zero in all 12 comparisons. Rushing gains are mixed. Actual actor/family/state are given; not a pregame forecast. Player effects include scheme, teammate and opposition confounding. 
| 2025 metric | Unit baseline | 16-game player |
|---|---:|---:|
| Catch log loss | .623668 | .616150 |
| Receiver EPA MSE | 1.595789 | 1.593426 |
| Receiving yards MSE | 86.637667 | 86.201492 |
| Rusher EPA MSE | .625303 | .625177 |
| Rushing play yards MSE | 38.193894 | 38.175726 |

## Injury workload blocker and correction
49076011058 failed in the full injury study despite synthetic tests passing: Arrow-backed player index rejected the mapped boolean array. Replace indexing with explicit player/status iteration; test Arrow-backed IDs and conflicting/unknown status. Exclude unsupported seasons rather than treating missing source as no OUT players. Retain prior games for usage history. Corrected run 49076338750 pending.

## Next experiment
Pregame player module uses scheduled teams, earlier calendar dates/weeks, candidate support from prior eight team games, previous three-game workload, 16-game player execution, and simple offense/defense blends. Compares historical per-game average to factorized unit and individual forecasts. All prior candidates including future zero-usage games retained; new actors aggregated OTHER; no actual current actor, volume or game-state input. Evaluate named player-game yard/count MAE and team aggregate MAE. Fixed coefficients are exploratory; no verified roster/availability integration, official stat reconciliation, calibration or distributional forecast. Qualifying regulation populations only. New run 49076427459 pending. Production unchanged.
