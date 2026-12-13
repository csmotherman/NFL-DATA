# Verified tactical matchup findings and directional research

Evidence: workflow 49074926195, job 150956614136, success. Both exposure tasks conditional on observed play family and actual pre-snap state. FTN blitz exposure is >=1 blitzer; heavy box >=8 defenders. Charted plays only.

## Tactical exposure
| Year | Blitz state log loss | Blitz with unit histories | Heavy-box state log loss | Heavy-box with unit histories |
|---|---:|---:|---:|---:|
| 2024 | .593246 | .584624 | .326043 | .315540 |
| 2025 | .596401 | .589431 | .297005 | .274186 |
| 2026 | .613438 | .599586 | .280089 | .262228 |

Paired game bootstrap intervals exclude zero for unit-history improvements in all six comparisons. Additional explicit compatibility interaction terms did not consistently improve over the simpler unit models. Marginal EPA estimates integrating predicted exposure did not consistently improve per-play MAE. EPA conditional mean should be assessed with squared error and aggregate predictions as well; MAE is more appropriate to a conditional median.

## Charted exposure drift
| Year | Blitz count/eligible charted dropbacks | Heavy box count/eligible charted runs |
|---|---:|---:|
| 2022 | 4783/20025 | 2127/13277 |
| 2023 | 5588/20596 | 2657/13044 |
| 2024 | 5755/20020 | 1268/13105 |
| 2025 | 5771/19618 | 1133/12995 |
| 2026 | 4387/14071 | 760/9413 |

Heavy-box prevalence changed from 20.37% in 2023 to 9.68% in 2024. Do not attribute this to coaching without investigating formation, game state and source coding changes. Non-null charting is not evidence of stable measurement across eras. Do not use actual charted exposure in a marginal forecast.

## Next experiment
Directional outcome research separates 15 mutually exclusive dropback outcomes (12 target depth/direction cells, sack, scramble, unknown) and four designed-run direction outcomes (left, middle, right, unknown). Actual subtype is a label, not a predictor. Use earlier calendar dates and weeks, eight prior games, sample-shrunk category frequencies and EPA deviations from historical league category means. Compare state, state+unit tendencies, state+matchup interactions; integrate predicted subtype probabilities with conditional EPA estimates and compare to direct EPA. Assess multiclass log loss/Brier, play MSE and conditional team-game EPA MAE. Aggregate evaluation uses actual family opportunities and state; not a pregame prediction. No verified personnel or opponent-strength adjustment in this module. New code and tests committed, full results pending. No production promotion.
