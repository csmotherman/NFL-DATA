# Verified regulation scoring bias and adaptation experiment

Scoring bias workflow 49079298845, job 150970424771 passed. Exact donor expectations at observed start states, not pregame forecasts. Actual opening/excluded points added only for matched diagnostic.

| Season | Variant | Actual total | Observed-state diagnostic | Rollout | One-step bias | Rollout minus diagnostic |
|---|---|---:|---:|---:|---:|---:|
|2025|context|45.70588|41.57592|42.87753|-4.12996|+1.30160|
|2025|context units|45.70588|41.56345|42.73392|-4.14243|+1.17046|
|2026|context|45.50515|44.34054|43.33932|-1.16461|-1.00122|
|2026|context units|45.50515|44.30956|43.39087|-1.19560|-.91869|

The conditional versus rollout difference includes state propagation, sampled opening states, excluded intervals and Monte Carlo noise; not causal attribution. 5652/4179 matched intervals. Do not apply a constant score correction as if it were verified.

## Adaptation ablation
New standalone module compares original saved context, context_units and historical score baseline to two revised simulations on matched 2025–26 games. Recent context proposal draws 75% from current/prior season and 25% from broad prior-three-season plus current earlier weeks. Scoring tilt reweights complete tuples via bounded rejection sampling, using prior eight-game offense and opponent-defense interval scoring rates, league shrinkage and venue adjustment. Same opening pairs and exact clock bounds within new variants, no scoring edits. Fixed weights are exploratory and not fitted to test outcomes. League recency and team propensity are hypotheses, not established causes of observed bias. Prior-only evidence, no official possession/rule feasibility, overtime or player availability. Evaluate margin/total empirical CRPS, MAE, bias, coverage, snap and start counts, acceptance rates and paired game bootstrap differences. 64 draws and different random streams versus saved original predictions limit precision. Validation pending. Production unchanged.
