# Verified matched-sample findings — 2026-12-13
Evidence: GitHub Actions run 49072913187, job 150950351268. Feature comparison and field semantics steps completed successfully. Results below are 2025 historical holdout, not untouched forward evidence.

| Variant | Margin MAE | Total MAE | Winner Brier | Regulation snaps MAE |
|---|---:|---:|---:|---:|
| Basic | 10.28547 | 10.87121 | .22119 | 6.28303 |
| Basic + situational | 11.48535 | 12.34882 | .29827 | 7.13411 |
| Basic + tactical | 10.70845 | 11.25944 | .24969 | 6.24399 |
| Basic + pace | 10.34816 | 10.85573 | .22624 | 6.00403 |
| All | 12.71851 | 12.65190 | .36259 | 7.18248 |
| Market reference | 9.72243 | 10.39338 | N/A | N/A |

272 games, 271 non-tied winner observations, all variants matched. Fixed ridge alpha 100 and logistic C .1. 28 basic, 294 situational, 96 tactical, 16 pace candidate columns; 424 usable full model columns in 2025. Results do not establish all features are intrinsically unhelpful: regularization, feature dimensionality, era and interaction structure differ. Market reference is closing/historical line, not same-time comparison. No strategy or production promotion.

## Redundancy
Discovery 2022–2024: early-down versus overall dropback rate rho .9591–.9718 (815 games). Non-RPO versus overall EPA rho .9223–.9530 (799 games). Do not double-count these as independent evidence. Tactical feature family is not intrinsically useless; evaluate targeted residual or interaction effects with training-only selection.

## Structural missingness
2026: left runs 3419/3419 gap known; right 3175/3176; middle 0/2827; unknown direction 0/80. Therefore the headline 69.4% run-gap coverage is largely structural. Preserve middle as an explicit direction bucket, not an imputed guard gap. Left/right gap coverage 6594/6595 = 99.985%. 2022 identical pattern: all 9997 left/right gaps known, 0/3322 middle. Do not silently convert unknown direction.

FTN read_thrown 2026: 6963 '1', 1634 CHK, 1490 '2', 1322 DES, 1029 SD, 198 '0'. Official dictionary labels 0 primary, 1 second, 2 third+; the observed 2026 mix warrants checking source conventions before interpreting it as progression. 2022 has no 0 values, 468 missing and one whitespace-prefixed CHK. Quarantine progression interpretation until clarified; preserve raw categories and audit changes. Non-null coverage alone is not validity.

## Research decisions
1. Keep core scoring forecasts unchanged. Existing production model and market are distinct baselines.
2. Pace features merit targeted further study; 2025 volume MAE fell by .279 plays (~4.4%) but consistency across folds and uncertainty remain unverified.
3. Use tactical data first to model intermediate outcomes (play selection, situational efficiency), with sample-aware shrinkage and matched target evaluation, not indiscriminate direct score regression.
4. Continue drive/scoring and box-score reconciliation. Boxscore audit is same-source cross-table validation, not independent truth.
5. Before any new production model, compare prespecified low-dimensional families and regularization in nested chronological folds, with locked forward confirmation.
