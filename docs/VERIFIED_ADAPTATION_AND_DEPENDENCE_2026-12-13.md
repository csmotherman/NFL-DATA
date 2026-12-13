# Verified recency and scoring propensity ablation

Workflow 49124269230, job 151112342778 succeeded. Matched 272 games in 2025, 194 in 2026. Original stored score pairs and two new 64-draw regulation simulations; empirical CRPS convention, distinct Monte Carlo streams across original/new. No overtime, official rules, personnel, or market comparison.

| Season | Variant | Margin MAE | Total MAE | Margin CRPS | Total CRPS | Total bias |
|---|---|---:|---:|---:|---:|---:|
|2025|score baseline|10.63482|10.63758|7.63708|7.57762|+.06807|
|2025|context|11.09984|10.91395|8.14876|7.91558|-2.82835|
|2025|context units|11.04400|11.25793|8.09984|8.05252|-2.97197|
|2025|recent context|10.95450|10.93382|8.09788|7.89103|-2.07548|
|2025|recent scoring tilt|10.70623|10.71921|7.89922|7.73158|-2.06032|
|2026|score baseline|9.89594|11.26015|7.24801|7.93398|-.30525|
|2026|context|10.45449|11.40536|7.66225|8.15175|-2.16583|
|2026|context units|10.56065|11.12556|7.74232|8.01642|-2.11429|
|2026|recent context|10.80791|11.54309|7.76872|8.29997|-1.67856|
|2026|recent scoring tilt|10.28447|11.37130|7.47885|8.17969|-2.08264|

Scoring tilt improves margin versus original unit model descriptively but still trails score baseline. 2025 margin CRPS delta vs baseline CI [.03610,.48415], 2026 [-.03175,.48388]. Total CRPS CIs include zero both seasons. Recent-only variant does not consistently help. Margin bias original units vs tilt: 2025 -1.91314/-1.01953, 2026 -1.04261/-.23566. 2026 empirical 80% total coverage .73711/.77835, total SD 12.27039/12.37116. Total scoring underprediction persists. 2026 new model snaps 120.56846 vs actual 121.08763, candidate starts 20.96923 vs actual 21.62887. Mean per-game acceptance .92515/.93674. Fixed weights and prior-only tilt remain exploratory. No promotion.

## New game-level uncertainty investigation
Workflow 49124526717 reuses verified observed-state expectations, half boundaries and original score draws. Test conditional scoring residual association across halves, orienting by first observed candidate team, with 2025-fit ridge and 2026 evaluation. Actual start states/counts make this a diagnostic, not a halftime/pregame forecast or causal latent-effect identification. Separate experiment fits four bounded score-pair reweighting coefficients by regularized empirical CRPS on 2025 out-of-sample ensembles, evaluates 2026, preserves score-pair support, monitors effective draws, margin/total calibration and paired differences. Cannot extend finite support or validate underlying paths; original simulator only, not newest adaptation. Both experiments pending. Repeated retrospective analysis requires untouched prospective confirmation. Production unchanged.
