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


## Continuation: completed experiments and chronological audit

### QB increment and final-score reference (verified run 49701129752)
Final score, common market-available games (2025 n=272; 2026 n=208), combined margin+total CRPS:
| Candidate | 2025 | 2026 |
|---|---:|---:|
| Team dynamic | 14.7693 | 14.9568 |
| Previous QB | 14.7525 | 14.9957 |
| Timestamp-qualified chart QB | 14.7630 | 15.0007 |
| Actual dominant QB (oracle only) | 14.6485 | 14.8315 |
| Historical market reference | 14.3562 | 14.3264 |

Chart QB accuracy among available team-game charts: 485/544 in 2025, 355/388 in 2026. Neither deployable QB variant shows reliable improvement in combined CRPS over team dynamic; the chart delta intervals cross zero in both years. Previous-QB delta intervals also cross zero overall and are positive in the retrospective QB-change cohort in both years. No promotion. Market reference beats team dynamic on combined CRPS (paired week-bootstrap 95% intervals 2025 [-.664,-.172], 2026 [-.863,-.406]); quote timing remains unverified. Do not conflate final and regulation targets.

### Whole-path CDF bridge (verified run 49701301131)
Common regulation games (2025 n=272; 2026 n=194), combined CRPS:
| Candidate | 2025 | 2026 |
|---|---:|---:|
| Direct champion | 14.7282 | 14.7999 |
| CDF match, penalty 1 | 14.8879 | 14.9032 |
| Original hybrid | 15.1204 | 15.2372 |
| Raw simulator | 15.6308 | 15.6585 |

CDF match improves on original hybrid in both periods (paired delta 95% intervals [-.425,-.036], [-.584,-.102]). Mean ESS 56.72/64 and 57.16/64, half-margin CRPS 5.542 and 5.265 (original 5.621 and 5.393). Remains behind direct forecasts, finite 64-path archive, no prospective proof. Keep as research candidate for larger-support experiments. The tested summary paths do not certify player-level conservation after reweighting.

### Gate 1: chronological availability audit (implemented; CI not yet verified)
Code: src/chronology_audit.py. Workflow: .github/workflows/prime-chronology-audit.yml.
- Compare nominal earlier weeks against scheduled kickoff in UTC, with 0, 4, 6, 24 and 48-hour assumed delays.
- Distinguish full schedule scope for Elo from the existing matched panel scope for weekly Kalman; count affected games, source-target pairs and shared-team exposure.
- Preserve retrieved schedule snapshot and SHA256. This is a current source vintage, not a historical as-of snapshot.
- Compare original weekly Elo features with delayed chronological Elo features; chronology also changes same-week updates so differences are not solely attributable to leakage.
- Synthetic tests cover postponed games, simultaneous kickoff, unavailable outcomes and invalid timestamps.
- Gate remains open until CI results are verified. Confirm actual completion/publication timestamps and source revisions independently; do not label assumed delays point-in-time certification.
- Next: build corrected state-space and rolling features on an explicit prediction cutoff and release ledger, rerun matched forward folds, then compare compact and wide models and freeze the Week 15 shadow forecast. No production changes.


## Continuation: chronology gate results and event-time model
Verified run: https://github.com/csmotherman/NFL-DATA/actions/runs/49702124746 (success).
- Full schedule 4,383 games; existing regulation model panel 4,335 games.
- For both scopes, potential earlier-week exposure counts at scheduled kickoff plus assumed release delays 0/4/6/24/48 hours: 0/0/0/0/3 games and pairs. At 48h: two games in 2024 and one in 2026; none shares a team with the implicated prior game.
- Weekly and chronological final-score Elo features are identical across all 4,383 schedule games for 4, 6 and 24-hour delays.
- Retrieved schedule parquet SHA256: 6a53913fe3206cd1a503904f0927ea23fa2bf98cb565e875d473913825c34c4d. Current vintage only.
- The timestamp parser regression was corrected; all three unit tests and full audit passed. No evidence of scheduled cross-week exposure at <=24 hours **at scheduled kickoff**, not proof of actual finish/publication timestamps, historical source vintage, or every feature's availability. The audit used kickoff cutoffs; the new forecast experiment uses one hour before kickoff.

Implemented src/chronological_model_research.py and .github/workflows/prime-chronological-model.yml. Six controlled point candidates: nominal-week baseline, release-gated weekly controls (6/24h), event-time Kalman/Elo and rolling score features (6/24/48h). Each has unconditional and conditional paired empirical residual distributions (12 variants total). All share panel scope, annual ridge folds and earlier OOS error histories; comparisons use margin+total CRPS, MAE, Brier, log loss, coverage and paired week bootstrap. Unit tests enforce strict cutoff, simultaneous kickoff, delay, order invariance and release-gated weekly behavior. Historical source availability remains assumed; current-year 2026 is exploratory. CI pending for expanded experiment; no results or deployment claim. Keep main unchanged.


## Continuation: completed chronological tournament and feature-family ablation
Verified expanded run: https://github.com/csmotherman/NFL-DATA/actions/runs/49702417015 (success).
Matched regulation CRPS sums (2017–24 n=2111; 2025 n=272; 2026 n=208):
| Model | 2017–24 | 2025 | 2026 |
|---|---:|---:|---:|
| Weekly matched | 14.99687 | 14.69006 | 14.85812 |
| Weekly matched local | 14.99324 | 14.68008 | 14.86628 |
| Release-gated weekly 6h / 24h | 14.99687 | 14.69006 | 14.85812 |
| Release-gated weekly 6h / 24h local | 14.99324 | 14.68008 | 14.86628 |
| Event-time 6h | 14.99852 | 14.69408 | 14.87360 |
| Event-time 6h local | 14.99507 | 14.68367 | 14.88164 |
| Event-time 24h | 14.99811 | 14.69404 | 14.87024 |
| Event-time 24h local | 14.99445 | 14.68373 | 14.87819 |
| Event-time 48h | 14.99754 | 14.68888 | 14.87405 |
| Event-time 48h local | 14.99424 | 14.67877 | 14.88240 |

All event-time paired week-bootstrap intervals vs weekly matched cross zero. Release-gated controls reproduce nominal-week scores (to numerical precision) with a one-hour forecast cutoff and assumed 6/24h release delay. Retain simpler weekly 6h release-gated base for next research, not production promotion; no actual archived source vintage available.

### Feature ablation, phase A (implemented, results pending)
Code: src/feature_family_ablation.py. Workflow: .github/workflows/prime-feature-family-ablation.yml. Revised run: https://github.com/csmotherman/NFL-DATA/actions/runs/49702785971.
18 point candidates (compact, seven single additions, all, two grouped additions, seven drop-one), each scored with unconditional and local distributions (36 fixed distribution candidates). A 37th prior-only selector chooses among the fixed variants using three previous OOS seasons. Base changed from event-time 6h to release-gated weekly 6h after chronology results, before inspecting ablation results. Extra rate features are independently rebuilt with denominator weights over eight released team games, at least three valid observations, six-hour assumed availability and strict one-hour cutoff. Actual target games never enter their own features; current retrieved data snapshots are hashed, not historical vintages. Additional features use game-specific rather than weekly cutoffs; imperfect isolation of timing effects. Families: EPA, yards, completion/CPOE, first downs, sacks, turnovers, pace/pass rate. First downs and sacks are not actual success rate or tracking pressure. No play-level explosives/red zone/weather/player additions in this phase. Future phase: opponent-adjusted play-level success/explosive/red-zone splits and incremental testing on matched cohorts; historical 10k path backtests and prospective frozen forecast still required. No production changes.


## Continuation: play-by-play feature optimization (phase B)
Implemented src/play_feature_ablation.py and .github/workflows/prime-play-feature-ablation.yml.
- 17 point candidates: compact release-gated weekly baseline, six isolated raw play-level families and six opponent-adjusted equivalents, plus raw/adjusted all-family and core-family combinations. Each receives unconditional and local empirical score distributions; 34 fixed distribution candidates plus a prior-only selector.
- Regulation scrimmage definitions from the existing canonical play masks. Success = EPA > 0; dropback explosive = at least 20 yards, designed rush explosive = at least 10 yards; red-zone per-play EPA/success (not trip TD rate); early-down and neutral EPA, third-down conversion, QB hit/sack rates, pass/rush EPA.
- Raw and adjusted rates use identical prior evidence, with opportunity denominators, current/prior-season weights 1/.2, min 30 observed opportunities, additive offense/defense ridge alpha 8. Defensive output is production allowed. Earliest weekly scheduled kickoff minus one-hour forecast horizon and assumed six-hour availability. No same-week outcomes.
- Reconcile panel schedule scores and kickoff fields; verify every team-game has success facts, record metric-specific source coverage by season, preserve aggregated source facts and schedule hashes. Current corrected data only; no archived publication or vintage claim.
- Synthetic tests for shrinkage, missing evidence and unreleased games. Results pending. QB hits/sacks are not tracking pressure. The study tests incremental signal vs compact scoring model, not vs the yet-unverified phase A winner. A combined feature-family tournament must precede recency optimization, historical 10k path calibration and prospective promotion. No production changes.


## Continuation: completed feature ablations and combined tournament
Verified phase A: https://github.com/csmotherman/NFL-DATA/actions/runs/49702785971. Verified phase B: https://github.com/csmotherman/NFL-DATA/actions/runs/49703069626. Both successful. Phase B processed 4,383 games and 773,331 raw play records, with minimum annual observed metric coverage above 99.99% for the defined eligible populations (not proof of source semantic accuracy).
Combined margin+total regulation CRPS (2017–24 n=2111; 2025 n=272; 2026 n=208):
| Variant | 2017–24 | 2025 | 2026 |
|---|---:|---:|---:|
| Compact baseline | 14.99687 | 14.69006 | 14.85812 |
| Best box-score per period | 14.98797 (yards local) | 14.60672 (efficiency local) | 14.80755 (first downs) |
| Best play-level per period | 14.98343 (raw EPA local) | 14.67537 (adjusted explosives local) | 14.78795 (raw situational) |
| Prior-only box selector | 14.99026 | 14.64692 | 14.88584 |
| Prior-only play selector | 15.03135 | 14.70241 | 14.85149 |

All retrospective period winners' paired intervals against compact cross zero. Full adjusted play model 2017–24 CRPS 15.16242, difference 95% [.08670,.24330]; full box model 15.08937, interval [.02911,.16119]. Prior-only play selector significantly worse in 2017–24, interval [.00525,.06568]. Feature selection instability is evidence against a large hard-selected model. No claim that opponent adjustment consistently improves predictions. No promotion.
- Combined experiment implemented in src/combined_feature_tournament.py, workflow .github/workflows/prime-combined-feature-tournament.yml. Reuses pinned artifacts from both successful ablations and long benchmark; verifies game IDs/truth and records input hashes.
- Seven compact feature combinations at ridge penalties 100, 300, 1000 (21 new point models) plus eight archived candidates. 58 fixed distribution variants, one prior-only selector, equal and shrunk prior-OOS CRPS convex pools of eight archived candidates. Pool mixes full paired score supports, not independently sampled margins/totals. Prior three OOS seasons only for fitted weights; half shrinkage to equal weights. Candidate families motivated by earlier results, so retrospective selection remains exploratory, even with chronological fits.
- CI/results pending. Next: grade compact pools vs baseline and wider ensemble on common games, recency/decay and matchup increment tests, final-score calibration, historical simulation validation and frozen future forecasts. Main unchanged.


## Continuation: combined results and recency/regularization controls
Verified combined run https://github.com/csmotherman/NFL-DATA/actions/runs/49708546987 (success).
Combined regulation CRPS (2017–24 n2111; 2025 n272; 2026 n208):
| Variant | 2017–24 | 2025 | 2026 | Game-weighted all 2591 |
|---|---:|---:|---:|---:|
| Compact | 14.99687 | 14.69006 | 14.85812 | 14.95352 |
| Yards + raw play EPA alpha1000 local | 14.95125 | 14.67248 | 14.85967 | 14.91463 |
| Yards + raw play EPA alpha1000 | 14.95297 | 14.68697 | 14.84913 | 14.91671 |
| Yards + adjusted explosives alpha1000 local | 14.95867 | 14.66656 | 14.91430 | 14.92444 |
| Box efficiency alpha100 local | 15.03451 | 14.60672 | 14.84681 | 14.97453 |
| First downs + situational alpha100 | 15.05274 | 14.67903 | 14.75558 | 14.98965 |
| Equal pool | 14.97963 | 14.65169 | 14.81670 | 14.93212 |
| Learned pool | 14.98005 | 14.65147 | 14.81649 | 14.93242 |
| Prior selector | 14.99183 | 14.67248 | 14.85967 | 14.94770 |

Top pooled historical candidate yards+EPA alpha1000 local improves compact by 0.2601% across the three periods; 2017–24 nominal paired interval [-.08345,-.00571], recent intervals cross zero. Four alpha1000 variants nominally improve 2017–24; no multiplicity correction. Equal vs learned pooling differs negligibly. Situational alpha100 improves 2026 CRPS but worsens 2017–24 and has worse 2026 Brier than compact. No confirmed champion or production promotion. All historical periods repeatedly examined.

Implemented src/recency_research.py and .github/workflows/prime-recency-research.yml: six controls (compact/original yards+EPA at alpha100/300/1000), plus eleven weighting rules each applied to score-only, rich score+efficiency, and efficiency-only (39 point candidates, 78 distribution variants plus prior selector). Fixed 3/5/8/12/16-game windows; 3/5/8/12-game exponential half-lives, capped at 32 games/current+prior season; asymmetric offense/defense 3/8 and 8/3. Denominator weighting; strict shared earliest-week cutoff minus 7h (one-hour forecast plus six-hour assumed release); missing data remain unknown. Three-game score anchor and dynamic rating state fixed while replacing long scoring window. Reuse pinned source and prior forecast artifacts; exact regression checks for compact alpha100 and original rich alpha1000; direct comparisons vs compact alpha1000 isolate shrinkage vs information. New fixed8 differs from original mixed-cutoff rich inputs. CI pending; no results claim. No changes to main.


## Continuation: recency results and matchup interactions
Verified recency run https://github.com/csmotherman/NFL-DATA/actions/runs/49711189109 (success; all tests, pinned-input downloads and exact point forecast regression checks passed).
Combined regulation CRPS (2017–24 n2111; 2025 n272; 2026 n208):
| Variant | 2017–24 | 2025 | 2026 | All 2591 weighted |
|---|---:|---:|---:|---:|
| Compact alpha100 | 14.99687 | 14.69006 | 14.85812 | 14.95352 |
| Compact alpha300 | 14.98565 | 14.69709 | 14.85823 | 14.94513 |
| Compact alpha1000 | 14.97749 | 14.71082 | 14.87165 | 14.94100 |
| Original rich alpha1000 local | 14.95125 | 14.67248 | 14.85967 | 14.91463 |
| Rich half3 local | 14.94916 | 14.66752 | 14.83431 | 14.91038 |
| Rich half3 | 14.94921 | 14.68010 | 14.82495 | 14.91098 |
| Rich off3 def8 local | 14.95326 | 14.66328 | 14.82237 | 14.91231 |
| Efficiency fixed5 local | 14.96723 | 14.63685 | 14.88017 | 14.92555 |
| Efficiency half12 | 14.97149 | 14.70503 | 14.80018 | 14.92977 |
| Prior selector | 14.97036 | 14.67248 | 14.85967 | 14.93020 |

Rich half3 local retrospectively leads across 2591 games, 0.2885% improvement against original compact, 0.2050% vs equally regularized compact, but improves previous rich local only ~0.0285%. Nominal 2017–24 paired 95% CI vs original compact [-.08931,-.00435], vs equally regularized compact [-.07059,.01178]. No candidate significantly improves strong compact in any evaluation period. 2026 rich half3 local Brier .49197 vs original compact .48652, so score-distribution gains do not imply better winner probabilities. No multiplicity correction or untouched holdout; retain compact, rich half3 and asymmetric challengers, no definitive selection.

Implemented src/matchup_interactions.py and .github/workflows/prime-matchup-interactions.yml. Five feature designs (efficiency, style, situational, full, recent efficiency), each with exactly matched additive main effects and three interaction-specific penalties (1000, 3000, 10000); 20 point candidates plus four archived controls, 48 distribution variants and prior-only selector. Products match each offense with opposing defense allowed; training-only median imputation and scaling; independent shrinkage of interaction block while main ridge alpha fixed at 1000. Direct within-design paired comparisons separately for conditional/unconditional residual support; archived original-rich and recent-rich exact point regression checks. Pinned artifacts, no new source-vintage claims. Style is broad pass-rate proxy, not actual coverage or scheme data; interactions cannot establish causal exploitation. CI pending. Next prioritize final-score/OT and frozen prospective forecasts over marginal retrospective tuning. Main unchanged.


## Continuation: matchup findings and final-score/OT calibration
Verified matchup run https://github.com/csmotherman/NFL-DATA/actions/runs/49779319078 (success). Exact additive forecast reproductions passed. In 90 within-design comparisons (5 designs, 3 penalties, 2 residual rules, 3 periods), 29 improved CRPS, 0 significantly improved, 0 significantly worsened. All interaction variants had higher game-weighted CRPS than their respective additive control over 2591 evaluated games. Recent efficiency additive local = 14.910377; best corresponding interaction (penalty10000 local) = 14.911582; best unconditional interaction increment = +.000957. 2025 style interaction1000 unconditional delta -.034880, CI [-.08809,.01900]; 2026 recent efficiency interaction1000 delta -.016893, CI [-.07032,.02722]. Reject tested interaction blocks for now; no claim about actual scheme/coverage interactions. Preserve additive candidate and controls. No production changes.

Implemented src/final_score_research.py and .github/workflows/prime-final-score-research.yml. Three pinned regulation point models (compact alpha100, compact alpha1000, rich half3 local) each evaluated with 7 final distribution variants (21 total) and 3 regulation calibration variants (9 total). Exact joint empirical score support, score-ledger checks, key absolute margin and total bin factors learned solely from prior three OOS seasons (25 pseudo-games/bin, ratio capped .5–2), tie probability and common margin diagnostics. OT only on tied regulation paths, preserving all non-tied outcomes and probability mass; pooled, era-shrunk, and local forecast-margin empirical OT increment kernels. Direct final residual anchor and no-OT diagnostic controls. Regular season rule eras 2010–11 sudden death, 2012–16 modified 15 min, 2017–24 modified 10 min, 2025+ both teams possession opportunity subject to 10 min (NFL official rulebook https://operations.nfl.com/the-rules/nfl-rulebook and https://www.nfl.com/news/looking-at-tweak-to-kickoff-other-rules-changes-for-2025-season). Sparse 2025+ data require shrinkage fallback, so no guarantee of possession-level rule legality or clock realism; this is a statistical distribution benchmark, not the finished rules simulator. Direct final residual control is anchored to regulation point forecast, not separately fitted final-score regression. Actual key-number, calibration, win probability and CRPS metrics pending CI. All historical periods reused; prospective testing needed before promotion.


## Continuation: final-score results and football-specific score distributions
Verified final-score run https://github.com/csmotherman/NFL-DATA/actions/runs/49791940944 (success). Across 2591 evaluation games, game-weighted final CRPS rich half3 pooled OT 14.996979; era/local 14.997111; margin calibrated era/local 14.998102; direct final residual 14.998553; no OT 15.000395; compact alpha1000 pooled 15.027844; compact alpha100 era/local 15.040112. Rich pooled OT final outcome log loss .652143 vs no OT .673177 (3.12% lower). Rich era/local winner accuracy 64.42%, compact alpha1000 pooled 64.69%; neither is an independent prospective validation. All three models' combined margin/total reweighting worsens 2017–24 CRPS with nominal paired intervals excluding zero; retain unadjusted and margin-only challengers. Rich regulation OT forecast vs actual: 2017–24 3.157% -> 4.423% calibrated vs 5.590%; 2025 3.338% -> 4.861% vs 5.147%; 2026 3.181% -> 4.157% vs 6.731%. 2017–24 absolute margin 3 predicted 6.02% -> 9.38% vs 11.23%, margin 7 5.12% -> 7.38% vs 8.10%. Only 28 OT games in 2025+ panel. Explicit OT retained, rule-era kernels nearly identical. No final-score model promotion.

Implemented src/structured_score_research.py and .github/workflows/prime-structured-score-research.yml. Two pinned point anchors (compact alpha1000 and rich half3 local), nine regulation distributions per anchor: exact empirical, margin-calibrated empirical, 10000 sampled empirical, compound Poisson, paired shared-volume Poisson, categorical possession-count proxy, and three fixed 50/50 empirical/structured hybrids. 18 regulation and 18 final-score evaluations; common era/local OT extension. Reconstruct scoring bundles from play-level deltas and same-side successful tries; require exact regulation score reconciliation for every panel game. Paired possession counts based on distinct legal-snap fixed-drive/offense pairs, missing and mixed IDs explicitly audited. Scoring mark distribution and paired volume drawn only from previous three seasons; expected point anchors fixed; no test-game volume leakage. Each structured and sampled empirical candidate generates 10k regulation paths per game; hybrids mix exact finite supports; OT extended analytically. Exact empirical control isolates sampling noise. Key-margin, OT, CRPS and Brier/log loss tracked; runtime and scoring source counts exported. No ordered drive, actual clock, player-level attribution or legal OT simulator: defensive/special teams marks are team opportunity proxies, not literal offensive drive outcomes. Current corrected PBP not historical vintages; repeatedly inspected folds. CI pending, production unchanged.


## Continuation: structured scoring results and chronological drive blocks
Verified structured-score run https://github.com/csmotherman/NFL-DATA/actions/runs/49793406756 (success). Source: 4335 panel games, 36462 scoring bundles, 599746 eligible snaps, 0 missing drive IDs, 6 mixed drive identifiers; all regulation points reconciled. Game-weighted final CRPS across 2591 games: rich hybrid possession 14.982568; exact empirical 14.997111; empirical 10k 14.996758; margin-calibrated empirical 14.998102; pure possession 15.003933; hybrid Poisson 15.026772; pure Poisson 15.197222; shared volume Poisson 15.278493. Rich hybrid final CRPS 2017–24 15.01788 vs 15.03209, 2025 14.77028 vs 14.78485, 2026 14.90183 vs 14.91973. All three paired intervals cross zero. Compact hybrid nominally improves regulation and final in 2017–24; no multiplicity correction. Rich hybrid winner accuracy 64.03% vs empirical 64.42%, Brier .444063 vs .443841. 2017–24 regulation hybrid tie 3.318%, abs margin3 6.163%, abs margin7 5.632% vs actual 5.590%, 11.227%, 8.100%. Generating independent scoring marks does not solve key-margin calibration. Retain empirical and hybrid possession as challengers; reject tested pure Poisson architectures.

Implemented src/clock_simulation_research.py and .github/workflows/prime-clock-simulation-research.yml: 10k paths per game for each of two ordered drive-block variants (clock-conditioned vs clock+score-conditioned), plus their fixed 50/50 empirical hybrids and exact empirical control; five regulation and five final-score variants. Reconstruct consecutive fixed-drive/offense/half blocks from legal snaps, allocate intervening ledger points to preceding block (opening prestart scoring to first), reconcile all regulation points, export half scores, snaps, blocks and anomaly audit. Prior three seasons only, time bands <=120/<=300/>300 seconds and five margin states; 25% broad fallback, approximate pregame anchor score tilt, paired own/opponent points, same-team transition flag, half resets and second-half initial possession opposite first. Block durations crossing half boundary truncate and cannot credit future points; estimate partial snaps proportionally. Tests deterministic clock, terminal censoring and opponent scoring. Report predicted vs observed half scores, team snap and possession-block counts, score bias, CRPS, Brier, log loss, tie/key margins, runtime. Not official drive attribution; zero-clock blocks padded one second, prestart score allocation and truncation approximations explicit. No field position, timeout or play-level policy, actual coin toss, possession OT or player attribution yet. Current corrected data vintage and reused folds; no production deployment. CI pending.


## Clock data repair and retry
Original clock run 49826966923 failed at invalid block clock. Repair commit 8062448a42fd914b9d034dc31e8c29cbd62f78f8 added game/quarter clock fallback, bounded interpolation, monotonic fitting and half-level quarantine. Retry 49828580362 passed unit tests and 2010 source reconstruction (208 games, 4863 blocks, 11 raw clock increases, 25 adjusted starts, 5 quarantined halves, maximum adjustment 488 seconds), then failed in 2011 at reversed quarter labels in play-ID order. Commit a7b128344da31318120b44ed6ae5eede317b1c09 preserves source event order, quarantines halves with reversed quarter sequences, uses half-bounded monotone placeholders for audit only, and exports per-season source diagnostics before subsequent seasons/evaluation. Added tests for quarter reversal and exclusion of quarantined blocks from transition pools. No score labels changed or evaluation games intentionally dropped. No accuracy results from either failed run. Repair thresholds remain provisional; audit prevalence and potential selection bias before interpreting successful simulations. Production unchanged.


## Continuation: completed chronological benchmark and team play policy
Verified clock run 49846828315 success: 4335 games, 97251 drive blocks, 74/8670 quarantined halves, 244 zero-duration blocks, 68 prestart scoring events, no missing eligible snaps. 3359 scored evaluation/warmup games x 2 x 10000 regulation paths = 67.18M. 2591-game final CRPS empirical 14.997111, hybrid clock-only 15.006191, hybrid clock+state 15.006222, pure clock-only 15.102099, pure clock+state 15.105157. Pure clock variants significantly worse than empirical in 2017–24 and 2025. 2017–24 clock-only home scoring 21.92 vs 23.44 actual, away 21.63 vs 21.85; home snaps 61.73 vs 62.15, away 61.61 vs 61.67. Approximate anchor tilt and terminal censorship need improvement; clock-state sampling alone does not establish better forecasts. Previous hybrid possession remains leading retrospective final CRPS 14.982568. No production promotion.

User direction: learn actual team play choices and tempo by down/distance, field position, score and clock, not hand-set team rates. Implemented src/team_play_policy_research.py and .github/workflows/prime-team-play-policy.yml. Pinned completed-game schedule (2016–2026 week14); observed PBP classifications dropback/designed rush/punt/FG/kneel/spike, no conversions. Team, opposing defense and recent-eight-game contextual empirical histograms, shrinkage to league priors (50 pseudo-observations), explicit score-differential x first/second half x remaining-clock bins, 7 model controls, four targets (6-way action, yards conditional on action, elapsed game-clock seconds conditional on action/outcome, observed no-huddle). Weekly walk-forward as-of cutoff earliest kickoff minus seven hours, previous season plus prior weeks, no target game in history. Tests urgency distinction, release gates, count lookup and probability normalization. Evaluation held-out actual pre-snap state, not a pregame simulator; yardage and tempo additionally conditional on observed action/outcome, to be generated at simulation time. Score results per game and late-leading/trailing/tied, play-weighted log loss/Brier/accuracy or CRPS/MAE, game-cluster paired bootstrap. Export actual 2026 team urgency counts and observed pass location/length, run location/gap distributions; no pretending outcome tags reveal original coaching calls, route concepts or coverage. Observed inter-snap game-clock gaps exclude terminal and negative intervals; not real-time pace. Bins, shrinkage and window length are research assumptions, not hand-assigned team probabilities. Current corrected data, no pristine holdout. CI pending.


## Continuation: team policy results and joint regularized models
Verified team policy run 49850906833 (success). Source 2847 games, 390445 eligible actions, 319969 observed tempo gaps, 351253 valid yardage observations, 131 reversed clock gaps omitted. Matched 354645 test decisions. League full situational call log loss .648825 / accuracy 66.05%, basic .721102 / 61.89%, recent offense .681469 / 65.48%, offense .682664 / 65.26%, defense .686401 / 64.77%, recent offense+defense .763029 / 61.61%, offense+defense .780686 / 60.65%. All team histogram variants deteriorate call log loss in every window. Late leading situational vs basic 1.002826 vs 1.555187 (35.5% lower), late trailing .663230 vs .825695 (19.7% lower), joint extra state not score-only causal effect. Tempo CRPS league state 4.921154 vs basic 5.292839, offense 5.007124. No-huddle offense log loss .278859 vs league .289327 (3.62% lower), nominal improvement in 2017–24 and 2025, not significant 2026; recent offense nominally improves 2026. Yard CRPS basic 3.968596 vs league state 3.970828, offense+defense lowest point MAE 5.615337 but worse distribution CRPS 3.994872. Team histogram construction can dilute detailed league situational baseline through coarse geometric blending and multiplication of offense/defense; poor results do not establish absence of team identity.

Implemented src/regularized_play_policy.py and .github/workflows/prime-regularized-play-policy.yml: pinned observed-action and weekly-control artifacts; refit every four nominal weeks with prior year and release-gated earlier weeks, compare frozen same-history histogram and original weekly league histogram. Seven joint L2 multinomial models per task (league, offense main, two team-context penalty strengths, offense+defense, recent weighted league and matchup); two additional matched gradient-boosted classifiers per categorical policy target (league/team). Continuous hinge state features plus categorical football interactions; team effects penalized via feature scaling, no manual team rates. Conditional yardage and tempo bin probabilities expanded to exact integer support with training-only observed within-bin shape; preserve outcome/action conditioning. Four tasks, 36 model-task combinations including frozen histogram, plus 4 archived weekly controls = 40; game-cluster bootstrap and late-state segments. Export team/season/urgency aggregate predicted and actual action probabilities and yard/clock/no-huddle means with denominators, weekly scores and convergence warnings. Refit interval, bins, penalties and recency half-life are candidates, not proven optima. Conditional observed state only, not simulated drives; no prospective validation or production change. CI pending.


## Phase 12 verified and Phase 13 observed play outcomes
Run 49852935659 succeeded, 354645 conditional action decisions, 319216 yard/no-huddle and 290690 tempo observations. Overall call log loss tree_league .519749 (72.32% accuracy), tree_team .529424 (72.18%), linear_team_state_strong .551994, linear_league .555239 vs weekly league_state .648825 (66.05%). Late leading tree_league .437920 / 81.94% vs histogram 1.002826 / 52.95%; late trailing .419443 / 83.61% vs .663230 / 72.77%. Best retrospective tempo CRPS linear_team_state_strong 4.111924 vs 4.921154 baseline; yards linear_team_main 3.941586 vs 3.970828; no-huddle tree_team .261481 vs .289327, though tree_league .265124 and better in 2026. Team-specific effects are not uniformly beneficial. These are conditional, retrospective results, not full-game forecasts. Runtime 5531.36 summed model seconds, 1029 convergence warnings, so linear results provisional; further numerical checks required before reuse. Four-week model refit versus weekly histogram control. No production promotion.

Phase 13 implemented src/play_outcome_research.py (8f0df5aa80cd89e8c0b2c49fc3ca8fbdf3eab73a), workflow .github/workflows/prime-play-outcome.yml (16bc4940a1f40ea282da22f7f2849647ea69c2fa). Reuse pinned actual actions and complete schedule, supplement raw flags and timeouts by exact game/play key. Distinguish underlying rush/completion/incompletion/sack/scramble/interception/other dropback plus lost-fumble bit, exclude unknown outcomes. Clean same-possession scrimmage down/distance/field transitions audited against actual next action; current and intervening penalties, turnovers, scores and possession/half boundaries excluded from simple rule audit. Export mismatches and observed switch-start field positions/gaps. Four tasks: event, conditional exact-integer yardage, conditional clock gap, next-possession category. Compare histogram, league boosted tree, identity boosted tree and boosted tree with actual prior-only last-eight-team-game offensive and defensive rate/yard/tempo profiles and denominators; team profile updates weekly, model refit four-weekly, history cutoff prior week and assumed release delay. Profiles include late lead/trail dropback and tempo. No hand-set team probabilities; bin edges and model hyperparameters experimental. Scoring marks and observed switches exported, not yet generative special teams/terminal clock engine. No full drive simulation yet; no production change. CI pending.


## Phase 13 verified; Phase 14 conditional drive simulation
Run 49875303305 completed successfully. Source: 2847 games, 390445 actions, 351253 event labels, 299797 clean transitions, 298685 exact state matches (99.6291%), 1112 mismatches, 32989 penalty intervals, 55553 possession switches, 5694 half/game ends; timeout fields observed on all action rows. League boosted tree won all four Phase 13 tasks: event log loss .693847, accuracy 73.63%; next-possession log loss .039995, accuracy 98.81% vs histogram .157649 / 94.73%; conditional yards CRPS 2.854185 vs histogram 2.902922; conditional tempo CRPS 3.877119 vs histogram 4.915485. Identity/profile trees worse than league tree on all four tasks in all three windows with nominal paired intervals above zero. Conditional yardage/tempo comparisons to Phase 12 have richer observed conditioning, not end-to-end gains. Late-leading tempo CRPS 6.175349 vs 11.723212 histogram; late-trailing 4.180820 vs 7.027098. No full-game claims.

Phase 14 implemented src/drive_transition_research.py (4b9376a86d0a6d6ddfe37d1a8853a9560313537f; hardening 91b768c62cf73c082a39d898fb808ebb8ccd2985) and workflow .github/workflows/prime-drive-transition.yml (2fe8c7e0546425dd624245924ac43a6263446a31). Uses pinned actual observed actions/transitions and scoring ledger. Consecutive same offense/fixed drive/half blocks; regulation scoring marks allocated to intervals between eligible actions, prestart points separately accounted, full ledger reconciliation. Drive interval duration includes inter-possession clock gaps, not official TOP. Six matched models: whole-drive analog and sequential joint snap donor, each league/team/offense+defense. Prior-only contextual pools with support-based shrinkage, four-week freeze, no assigned team rates. Sequential state updates down, distance, field position, margin, clock, timeout budgets using clean football arithmetic or observed nonclean displacement/line shifts; terminal marks are empirical and not rules-complete. Timeout counts constrain transitions, not donor selection yet. Explicit rejection of incompatible marks/time/state, 24 donor retries, 64-step limit, unresolved paths flagged; require >=95% path completion in every variant to grade a start. Whole-drive analog reports clock infeasibility as diagnostic. Deterministic sample up to one eligible drive per offense/half/game, 128 draws/start/model; matched CRPS scoring/clock/snap/dropback/rush/no-huddle counts and game-cluster paired scoring CRPS uncertainty. Record exclusions and completion rates; no full game, player attribution or production claims. Source checkpoints and transition artifacts exported. CI pending.


### Phase 14 reporting recovery
Run 49924220941 completed source processing and all 49 simulation folds, then failed only in paired bootstrap summary: pandas GroupBy.diff resolves the method, not the column; use bracket lookup ["diff"]. Artifact 17055579959 uploaded successfully, including drive_scores and path_coverage, source progress and all folds. Verified logs: 2847 games, 390445 actions, 62432 drive intervals, 241 excluded source blocks, 29 prestart scoring events (49 home/55 away points), marked regulation 66932 home/62134 away points, plus prestart equals 66981/62189. 10364 sampled starts, 8704 common matched starts (83.98%); 1660 excluded by joint path completion rule. This is a material selection risk, not a complete-drive forecast accuracy claim. No comparative CRPS results yet. Fixed summary lookup and added regression test plus --summarize-existing path in commit 3161d75b22a94501807ce7e5bdfdb927c950fabd; skipped unnecessary automatic full rerun. Dedicated workflow .github/workflows/prime-drive-summary-recovery.yml (3deee7d22ae595dda7c3d00d56acb535310e08cf) downloads exact prior artifacts, verifies folds, model/score/coverage keys and expected counts, computes comparisons and matched-selection audit by late urgency, hashes saved inputs. No draws changed, no production change. Recovery results pending.


## Phase 14 recovered; Phase 15 clock-feasible drive sampler
Recovery run 49925177442 passed. Matched 8704/10364 starts (83.983%); 2017–24 n7106, 2025 n903, 2026 n695. Overall own-points CRPS analog_league 1.453788, analog_team 1.455377, analog_matchup 1.455688, snap_league 1.430260, snap_team 1.424339, snap_matchup 1.424555. Sequential models nominally improve vs analog league in 2017–24 and 2025, not 2026; no direct proof team increment over snap league. Snap_team scoring Brier .227386 vs .232058, clock CRPS 62.8111 vs64.2142, snaps CRPS 1.820319 vs1.849380; no-huddle CRPS worsens .435807 vs .415565. Snap_team predicts own points 2.1328 vs2.2607 actual; clock 184.56 vs194.08 actual, snaps6.065 vs6.218. Analog clock infeasibility ~9%, sequential failure ~3.6% of draws and rejection ~12%. Severe selection: late leading 74/418 (17.70%), trailing101/455 (22.20%), tied8/75 (10.67%), other8521/9416 (90.49%). Matched late starts substantially longer time remaining than exclusions. Do not promote or claim general drive accuracy; conditional comparison is biased toward early starts.

Phase 15: src/clock_feasible_drive.py commit 7704399a85758e43539546649701441e36844142; CI .github/workflows/prime-clock-feasible-drive.yml commit 1c16ed3073866fa15ce1e18e1eaf8c48c34f31fb. Reuses exact saved source and start sample, feasible integer index sorts state key and required gap, filters by remaining clock before draw; continuing action requires gap strictly less than remaining clock. Finer time buckets and urgency-preserving fallback, conditional timeout counts, team/opponent support mixtures. Half-ending donor accepted only when observed gap fits; elapsed extended to remaining clock (empirical terminal event approximation, not rules-complete; potential terminal hazard bias). Compare feasible whole-drive league, sequential league/team/matchup. Report per-model >=95% completed path coverage, failure, rejection, broad fallback, urgency strata and pairwise matched CRPS against feasible analog and archived snap_team. No fabricated scores, no forced path completion, no new full-game model. 128 paths, same 10364 starts and prior-only four-week folds; investigate terminal calibration and coverage before full-game simulation. No production change. CI pending.
