# PRIME NFL forecasting research — 2026-12-15
## Decision
Do not promote 10,000-path regulation simulation as the default score predictor. Retain it for coherent game scripts, and investigate anchoring complete paths to validated statistical forecasts. Keep production independent of research until a forward-test gate passes.

## Verified evidence
- 2010–2026 week 14 scoring reconciliation: 4,383 completed regular-season games (2010–20 2,816; 2021–25 1,359; 2026 208). All ledger totals reconciled with the official scoreboard. Model panel excludes early games lacking required pregame history.
- Week 15: 16 x 10,000 paths, minimum ESS 9,236.77. Relative to 10,000 paths, mean absolute home regulation win-probability differences: 512 .009466, 2,500 .003198, 5,000 .002459. Mean absolute per-team mean-score differences: .1040, .0440, .0320. These are numerical convergence diagnostics, not accuracy.
- Matched 2025 regulation games n=272: direct prior-OOS champion margin+total CRPS 14.7282; original hybrid64 15.1204; raw64 15.6308. Matched 2026 n=194: direct 14.7999; hybrid64 15.2372; raw64 15.6585. Hybrid minus direct paired week-bootstrap 95% intervals exclude zero in both periods. 64-path finite-support limitation.
- Advanced tournament: 19 model/distribution variants. 2017–24 n=2,111, 2025 n=272, 2026 n=208. Combined CRPS:
  - Learned stack: 14.9806 / 14.6491 / 14.9045.
  - Dynamic ridge: 14.9939 / 14.6765 / 14.8592.
  - Dynamic ridge + conditional historical errors: 14.9895 / 14.6668 / 14.8682.
  - Elo regression: 15.0453 / 14.7282 / 14.9750.
  - Production blend refitted to regulation: 15.3434 / 14.9824 / 15.2794.
  - Small MLP: 18.6753 / 16.4451 / 17.5904.
- Stack beats Elo baseline on 2017–24 (week-cluster difference interval [-.1094,-.0175]); 2025/26 intervals cross zero. Dynamic ridge competitive at much lower complexity. Mean model fit/predict wall time dynamic ridge .028s/annual fold, HGB .592s, Extra Trees 1.120s, MLP .487s; timings exclude ingestion, state creation, distribution calculation and different runner hardware. No claim of a globally optimal model.

## Literature and application
- Glickman & Stern, A State-Space Model for National Football League Scores (JASA 1998), https://doi.org/10.1080/01621459.1998.10474084 — time-varying latent team strengths, home field, season-to-season changes. Implemented Gaussian weekly batch filter with separate offense and defense and three fixed evolution speeds.
- Glickman & Jones, Models and Rating Systems for Head-to-Head Competition (2025 Annual Review), https://doi.org/10.1146/annurev-statistics-040722-061813 — dynamic ratings and tie-aware outcome models.
- Goldner, A Markov Model of Football (2012), https://ideas.repec.org/a/bpj/jqsprt/v8y2012i1n9.html — drive-state transitions, time and outcome dependence. Existing joint empirical interval sampler is an approximation, not the full absorbing play-chain model.
- Yurko, Ventura & Horowitz, nflWAR, https://arxiv.org/abs/1802.00998 — multilevel player effects and football-specific uncertainty. Test only timestamp-qualified QB candidate data; actual dominant QB is a separate oracle diagnostic.
- Brill et al., Moving from Machine Learning to Statistics: Expected Points in American Football, https://arxiv.org/abs/2409.04889 — dependent outcomes and overfit concerns. Preserve paired score residuals; cluster validation by game/week, not play.
- Gneiting & Raftery, Strictly Proper Scoring Rules (2007), https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf — proper CRPS, Brier and log score.
- Wang et al., Forecast combinations: an over 50-year review, https://arxiv.org/abs/2205.04216 — forecast averaging; use previous OOS seasons rather than current evaluation to estimate combination weights.
- Yao et al., Using Stacking to Average Bayesian Predictive Distributions, https://sites.stat.columbia.edu/gelman/research/unpublished/combine_predictive.pdf — simplex combinations based on predictive scoring. PRIME uses convex CRPS stacking of empirical distributions, not Bayesian posterior stacking.
- Gneiting & Katzfuss, Probabilistic Forecasting (2014), https://doi.org/10.1146/annurev-statistics-062713-085831 — calibration and sharpness. Compare prediction interval coverage and width, not merely winner accuracy.
- Comparative accuracy of judgmental and model forecasts of American football games, https://www.sciencedirect.com/science/article/abs/pii/S0169207007000672 — benchmark independent estimates against market/expert forecasts. Recorded schedule spreads/totals have no independently archived quote time; use as descriptive reference, not proven tradable signal.

## Current experiments
- Advanced tournament (completed): https://github.com/csmotherman/NFL-DATA/actions/runs/49700870879
- Long-history benchmark (completed): https://github.com/csmotherman/NFL-DATA/actions/runs/49700140194
- 10k Week 15 (completed): https://github.com/csmotherman/NFL-DATA/actions/runs/49699558501
- QB and final-score market reference: https://github.com/csmotherman/NFL-DATA/actions/runs/49701129752
- Complete script distribution bridge: https://github.com/csmotherman/NFL-DATA/actions/runs/49701301131

## Next gates
1. Audit postponed/overlapping weeks, data revision history, and kickoff timestamps. Weekly batch updates are not a guarantee that all previous-week games ended before next-week kickoff. Freeze chronological point-in-time input versions and test against actual availability.
2. Compare compact dynamic regression + empirical distribution models against wide ensemble for accuracy/runtime Pareto frontier; independent season/weekly forward record.
3. Test pregame QB change and player impact with timestamp-qualified evidence, not outcome-conditioned starter selection. Add schedule rest, venue and archived pregame weather where available.
4. Final-score distribution and regulation ties/OT calibrated separately; market benchmark must use the same final target. No simulated final-game probability before OT handled.
5. Bridge calibrated score distributions to coherent path weights; validate half scores, snaps, player-stat conservation, and effective sample size.
6. Rerun larger historical samples at 512/2,500/10k; measure both forecast quality and cost. Do not tune repeatedly on 2026 and call it untouched.
7. Frozen shadow forecasts before kickoff, actual results graded once, with explicit promotion criteria.
