# Research comparison protocol

The first feature study was descriptive. It did not establish that additional variables improve forecasts. The next study deliberately separates data discovery from production forecasting.

## Experiments
- Use one row per completed regular-season game and join both teams' prior offensive and defensive production. The latter means raw opponent production allowed, not schedule-strength-adjusted ratings.
- Preserve separate core EPA/efficiency, situational/depth/direction, FTN tactical, and explicit pace feature groups.
- Train fixed regularized comparison models on prior seasons in the charting era; evaluate 2023, 2024, 2025, and partial 2026 separately.
- Compare all families on identical game/target observations. Fit scaling and imputation on training only. No market line as a predictor. Market margin and total references are reported if present on every test row.
- Evaluate margin, total, winner Brier score (ties excluded for this binary comparison), regulation scrimmage volume, scrimmage drive counts, team dropback rates and measured game-clock intervals. These are not official total possessions or time of possession.
- Redundancy audit: compare advanced feature correlations with the closest basic feature in 2022–2024 only. Correlated features may still have incremental value; do not delete automatically.

## Semantic checks
Check gap coverage by run direction before interpreting missing run gaps. Inspect FTN quarterback read values by season (2022 primary-read coding differs), and distributions of blitz counts, pass rushers and play-action indicators. Distinguish actual zero, missing, and categorical source values. The denominator depends on the applicable population.

## Limitations and gates
- These are retrospective research folds already used for exploratory work. They do not constitute fresh untouched confirmation.
- Fixed ridge/logistic specifications are diagnostic, not optimized production models.
- Data uses latest corrected historical releases; publication-time availability still requires separate snapshots.
- Dominant QB identity in historical games is inferred after the game, not a verified pregame starter.
- Compare the same sample before claiming FTN adds value. Quantify uncertainty using game/season-aware resampling and confirm forward.
- Do not select a model or deploy on the basis of a single better season. Require adequate multi-season consistency, fair baseline comparisons, and a future locked test.
- Drive scoring, official box-score equivalence, team/personnel opponent adjustments and full field-by-field semantic review remain work items.
- No production predictions or simulator changes are made in this branch.
