# Verified pregame, opponent adjustment and injury workload results

## Pregame player production
Run 49076427459 passed. Same prior-only candidate support, zero-opportunity games retained. Factorized individual model versus three-game per-game mean:
| Season | Receiver yard MAE baseline/new | Rusher yard MAE baseline/new |
|---|---|---|
| 2023 | 13.245638 / 12.845987 | 8.936957 / 8.801279 |
| 2024 | 13.333978 / 13.141857 | 9.646767 / 9.520830 |
| 2025 | 13.016064 / 12.680580 | 9.025016 / 8.870561 |
| 2026 | 12.791135 / 12.594048 | 8.965450 / 8.908195 |

Team-level 2026 analytical receiving yard MAE 63.0851 -> 58.0228; designed-rush play yards 40.1271 -> 36.4356. Individual history adds only small incremental gains over factorized units and worsens 2025 rusher MAE slightly. Candidate population includes many low-usage players; no official prop stat or active roster claims. New actors grouped OTHER.

## Opponent adjustment
Run 49076594492 passed. All 12 intended specs available. Compare same recency-weighted evidence and minimum counts; different regularization choices are a confound. In 2026 adjusted vs shrunk raw weighted MSE improvement: success +2.40%, overall EPA +.86%, motion +.83%, sack +.20%, dropback +.17%, neutral -.11%, rushing -.31%, no blitz -.55%, blitz -3.52%, deep targets -3.56%, play action -4.01%, third-long -4.90%. Among positive 2026 results, only success rate's game-cluster interval excludes zero. 2025 third-long and deep targets materially worse. Do not promote every adjusted split.

## Injury workload
Run 49076645403 passed, Arrow status issue fixed. Timestamped records available 2020–24 only; 2025–26 schema lacks date_modified and excluded. Among 2024 team-games with >=10% prior-predicted mass assigned to timestamp-qualified OUT actors:
| Population | n | Prior3 TV | Proportional redistribution TV | Role-history TV |
|---|---:|---:|---:|---:|
| Dropbacks | 11 | .769915 | .344137 | .340233 |
| Designed rushes | 48 | .506167 | .363986 | .389143 |
| Identified targets | 78 | .417514 | .333249 | .341346 |
All three simple redistribution improvements also present in 2022 and 2023; prior zero-usage role history not consistently better. Actual OUT share zero in shown samples. No claim of causal effect or confirmed inactives. Injury report retention/timing not independently archived. Small QB-change sample. Use simple method as candidate, not validated deployment.

## Next validation
Run 49076826714 reuses verified player and rating prediction artifacts. Evaluate paired player losses by pregame predicted opportunity tiers (high >=5 receiving targets or >=10 designed rushes), including future zero usage. Test bounded raw/adjusted rating blends with weights fitted solely on earlier annual out-of-sample predictions. New experiment pending. All studies retrospective; no untouched forward confirmation or production promotion.
