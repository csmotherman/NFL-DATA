# Matchup-specific research: latest verified findings and next experiment

## Verified corrected feature tables
Run 49073988404 completed successfully, including conversion-excluded facts v1.1, source audits, scoring ledger, adjusted ratings, comparisons and targeted component studies. 112 features, 1,498,560 feature-window observations; 135,424 adjusted rating rows, 134,057 meeting minimum sample. Corrected 2025 core margin MAE 10.27817 vs all families 12.78105; core total MAE 10.86886 vs all 12.63859. Market historical reference margin 9.72243, total 10.39338. Targeted improvements remain marginal (core+pace points MAE 7.53222 vs core 7.54202; drives all targeted 1.17903 vs core 1.21499; snaps core+pace 6.60755 vs league mean 6.66240). No promotion.

## Verified context-preserving possession residual study
Run 49074354210 passed. Same-drive comparisons on actual drive-start state, weekly prior history, four chronological seasons:
| Year | Drives | Context loss | Residual team loss | Paired difference 95% game bootstrap |
|---|---:|---:|---:|---|
| 2023 | 5983 | 1.530155 | 1.524557 | [-.007863,-.003254] |
| 2024 | 5787 | 1.551578 | 1.547618 | [-.006288,-.001667] |
| 2025 | 5652 | 1.561693 | 1.557567 | [-.006630,-.001665] |
| 2026 | 4179 | 1.543472 | 1.541021 | [-.005310,.000273] |

Small improvements, three retrospective seasons with intervals excluding zero; partial 2026 interval includes zero. Game bootstrap does not address serial dependence/model selection. State variables are known only when the possession starts. Old field-only team approach worsens all four years. Corrected tables do not constitute fresh independent confirmation.

## Next experiment: play-level matchup
Use pre-snap state (down, distance, field zone, score, clock) to estimate dropback probability. Scrambles and sacks are dropback outcomes, not known play calls. For execution, condition on a chosen family, estimate EPA and sack probability, and compare contextual baseline, offensive history, both generic units, and context-specific unit histories. Realized target depth/direction and sack/scramble subtype only in explicitly diagnostic EPA analysis; never use them as pre-snap predictors. Use last eight games, residuals relative to state, fixed shrinkage, prior calendar dates and weeks, paired game-cluster uncertainty. No causal inference, no player availability claims, no opponent-strength adjustment in this experiment. The proposed study must pass and show incremental value before moving to finer matchup interactions or personnel adjustments. FTN alignment/pressure and specific matchup compatibility require separate conditional analyses. Production unchanged.
