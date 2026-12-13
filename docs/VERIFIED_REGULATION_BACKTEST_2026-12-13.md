# First regulation prototype: verified backtest and failure analysis

Workflow 49079056659, job 150969673635 passed. 466 games (272 2025, 194 2026), 64 draws per game per variant. All 1,809 historical games had paired opening states. First-half mean yards-to-go declined from 74.72 in 2023 to 70.22 in 2024, 68.83 in 2025, 68.65 in 2026; approximate era treatment justified. First candidate team same both halves 4/272 in 2025 and 7/194 in 2026; not necessarily kickoff receiving team.

| Season | Variant | Margin MAE | Total MAE | Margin CRPS | Total CRPS | Result Brier |
|---|---|---:|---:|---:|---:|---:|
|2025|score baseline|10.6348|10.6376|7.51735|7.46059|.51447|
|2025|context|11.0998|10.9139|8.03059|7.80665|.55560|
|2025|context + units|11.0440|11.2579|7.98265|7.94456|.55076|
|2026|score baseline|9.8959|11.2601|7.12425|7.81670|.51260|
|2026|context|10.4545|11.4054|7.54218|8.04288|.55114|
|2026|context + units|10.5606|11.1256|7.62396|7.90705|.56055|

Do not promote. Simulated totals underpredicted: 2025 actual 45.70588 vs context 42.87753 and units 42.73392; 2026 actual 45.50515 vs 43.33932 and 43.39087. Candidate starts/snaps broadly close: 2026 actual 21.62887/121.08763 vs units 21.31492/121.74581. No global context fallback reported. 236 zero-clock candidate starts across 12,416 2026 unit simulations; clock bounds alone do not prove rule feasibility. Nominal 80% margin/total coverage 2026 units .75773/.72680 vs baseline .80412/.79381; ties underpredicted (unit .04682 vs .06701). 64 draws limits probability precision. Regulation only, no overtime or player allocation. No market comparator, no independent future holdout.

New standalone diagnostics: reuse score draws and compare paired game errors/coverage/dispersion; fit convex baseline/simulation mixture using earlier season empirical CRPS only. Separate exact conditional expectation diagnostic reproduces prototype discrete donor mixtures at observed start states; compare aggregate one-step bias and rollout bias, using actual excluded/opening points only for attribution, not forecasting. Difference not causal: also captures excluded interval/initial state differences and Monte Carlo noise. Both tests/workflows committed, full validation pending. Production unchanged.
