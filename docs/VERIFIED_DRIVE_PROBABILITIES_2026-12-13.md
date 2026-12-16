# Verified possession probability and targeted component study — 2026-12-13

Evidence: drive workflow 49074148918, job 150954206813, success (conversion-excluded analytical snaps). Targeted component workflow 49073581327, job 150952445985, success (original pre-conversion feature definitions; superseded by corrected extraction pending full verification).

## Drive study
All nine known source outcomes represented; no new unknown labels. 2026 4,179 qualifying regulation drive starts and 3,781 eligible within-half adjacent transitions. Context uses starting field position, score differential, remaining half clock. Actual drive starts are conditional inputs, not pregame knowledge.

2025, 5,652 drives:
| Model | Log loss | Multiclass Brier | Most likely outcome accuracy |
|---|---:|---:|---:|
| League | 1.748179 | .788427 | .337933 |
| Context | 1.565276 | .733326 | .409236 |
| Context + field-only team effects | 1.631968 | .751164 | .382166 |

Context improved both probability scores compared with league in all ten 2017–2026 folds. Field-only team/opponent method worsened both scores relative to context in every fold. The latter combines full-state context with less-specific team field-position counts, which can erase useful game-state information. This is a hypothesis about why it underperformed, not proven causal attribution.

New weekly residual study preserves full-context probabilities and adjusts them with shrunk observed/expected team outcome ratios from the last eight prior games. Compares league, context, old field-only team, and residual methods on the same drives; earlier dates and weeks only, game-cluster bootstrap paired loss differences and calibration. No model promotion until verified. Same-game state variables are not pregame features.

## Targeted team component study, original definitions
2025, 544 team-game rows, same sample per target.
| Target | Core MAE | Best tested MAE | Variant |
|---|---:|---:|---|
| Dropback rate | .077936 | .077738 | Core + contrast |
| EPA/play | .132982 | .132860 | Core + identity |
| Elapsed clock interval (sec) | 2.545509 | 2.516711 | Core + pace |
| Regulation snaps | 6.735912 | 6.662978 | Core + pace |
| Scrimmage drives | 1.222697 | 1.188676 | All targeted |
| Points | 7.544252 | 7.533043 | Core + pace |

Marginal gains; no demonstrated statistically reliable incremental effects. For regulation snaps, the league-mean baseline MAE was 6.720124, better than core alone and only slightly worse than core+pace. Do not overstate progress. These are exploratory historical comparisons using old definitions. Rerun on version 1.1 and assess every fold, not just 2025. No tactical or betting model promotion.
