# Verified hybrid score results and full-path script research

Hybrid workflow 49124908271, job 151114368523 passed. Same 272 2025 and 194 2026 regulation games; empirical CRPS and finite score draws.

| Season | Variant | Margin MAE | Total MAE | Margin CRPS | Total CRPS | Result Brier |
|---|---|---:|---:|---:|---:|---:|
|2025|score baseline|10.63482|10.63758|7.63708|7.57762|.51489|
|2025|recent score tilt|10.70623|10.71921|7.89922|7.73158|.54373|
|2025|score anchor|10.48627|10.68698|7.55180|7.73735|.51457|
|2025|efficiency anchor|10.43296|10.82244|7.57395|7.74707|.51353|
|2025|hybrid score anchor|10.33020|10.51023|7.58181|7.56529|.51696|
|2025|hybrid efficiency anchor|10.23174|10.60931|7.49411|7.62630|.51227|
|2026|score baseline|9.89594|11.26015|7.24801|7.93398|.51290|
|2026|recent score tilt|10.28447|11.37130|7.47885|8.17969|.55367|
|2026|score anchor|9.88821|11.42107|7.08962|8.12963|.51297|
|2026|efficiency anchor|9.94773|11.67727|7.17221|8.19143|.53078|
|2026|hybrid score anchor|9.85778|11.34227|7.15888|8.12753|.53028|
|2026|hybrid efficiency anchor|9.80324|11.36155|7.13956|8.09767|.53037|

Advanced hybrid margin CRPS vs score baseline 95% game bootstrap [-.32111,.04056] 2025, [-.36342,.11759] 2026. No conclusive superiority. 2026 score anchor has lowest margin CRPS; baseline better total CRPS and Brier than advanced hybrid. Advanced hybrid total bias -.80771 (2025), -.68935 (2026); 2026 margin/total coverage .81959/.79897, effective draws 58.57/64, mean absolute score anchor gap .85507. Tie probability .04285 vs actual .06701. Better descriptive margin MAE than baseline both years, not general accuracy promotion. Repeated retrospective samples, not untouched confirmation.

## Full-path research
New module replays recent scoring-tilt sampler with identical prior artifacts, opening pairs and seed; requires exact score match for every archived draw before applying previously fitted efficiency-anchor weights to complete interval paths. Stores two opening states, half scores, per-team snaps and candidate counts, path weights, and ordered interval events including clock, field, lead, offense, points for/against and next state. Compare unweighted and reweighted identical paths against prior/current-season historical script vector baseline. Evaluate marginal CRPS/MAE for halftime and second-half scores, per-team and total snaps, per-team candidate starts, joint energy and compound-event Brier (halftime trailing then regulation win, large halftime margin, high first-half total, high game snaps). Historical script baseline has no team identity; paired raw vs hybrid is primary comparison. Exact score replay is necessary but not proof of identical original paths since original paths were not saved. No official possessions, overtime, play-level or player output, no full rule validation. 64 draws, fixed scales/weights, no promotion. New code and tests committed, validation pending.
