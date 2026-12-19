# Home-field momentum research

Exploratory study run December 19, 2026. No production changes. Source: nflverse PBP 2010–2025, regular season, non-neutral sites, competitive game states (pre-event WP 5–95%), at least 90 seconds remaining in half. Train 2010–2019; separate 2020 diagnostic; untouched 2021–2025 test for predictive comparison. Held-out association estimates are separately refit for inference and are not used to predict the test set.

## Reproduce

From this directory (Python 3.12):
```bash
python -m pip install pandas numpy pyarrow scipy scikit-learn statsmodels
mkdir -p data
for season in $(seq 2010 2025); do
  curl -fL "https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_${season}.parquet" -o "data/pbp_${season}.parquet"
done
python momentum_study.py
python play_momentum_study.py
```

The drive analysis uses recent two completed same-half drives' signed scrimmage EPA (including no-play EPA) as the exposure, with team orientation for the upcoming offense. Scoring outcome = nflverse fixed drive result Touchdown or Field goal; not actual conversion-adjusted points. Controls: spread, over/under, game and half time, field position, score differential, home indicator, season trend, earlier in-game EPA outside the recent window. Models: logistic GLM with game-clustered uncertainty, plus fixed-hyperparameter gradient-boosted classification. Predictive loss differences bootstrap whole games. The play study uses preceding scrimmage EPA within the same possession and controls down, distance, field, time, score, spread and venue. False-start outcomes are conditional on the eligible next down (not unconditional penalty rates). OLS game-clustered intervals for next-play EPA and false-start sensitivity; predictive holdout MSE.

## Findings

- 55,064 eligible drives from 4,115 games (16,906 drives within 1,333 games in the test set).
- Holdout raw scoring probabilities with positive vs negative momentum: home 47.27% vs 40.32%; away 44.60% vs 35.39%.
- Adjusted held-out change per one training SD of prior-two-drive EPA: home -0.136 percentage points (95% interval -1.392,+1.132); away -0.118 pp (-1.355,+1.134); home interaction p=0.983.
- Baseline vs momentum logistic test loss 0.6303054 vs 0.6303062; events version 0.6303843. Flexible trees provided a negligible improvement within bootstrap uncertainty.
- 330,656 eligible next-down events, 106,575 held out. Next-play EPA per previous-play SD: home +0.01349 (95% CI -0.00260,+0.02957), away +0.00961 (-0.00550,+0.02473). Home interaction p=0.614. Adding the feature slightly worsened holdout MSE. False-start differences were also statistically indistinguishable from zero.
- 2020 diagnostic: home +1.09 pp, away +3.59 pp per SD; interaction p=0.125. Not a crowd experiment: attendance is unobserved, restrictions varied, and season-specific differences confound comparisons.

## Decision

Do not ship a generic home momentum multiplier. Preserve consequences of game events via score, clock, field position and possession. Investigate attendance (including confirmed zero-attendance 2020 games), venue/team partial pooling, high-leverage downs, game-state and QB/staff changes, and separate next-drive turnover/TD/yardage outcomes. Validate on newer seasons without tuning to the current test split.

Limitations: observational estimates, aggregate two-drive signal, restricted situations, spread/total are proxies for pregame strength (not separate team and QB ratings), no measured crowd noise or attendance, and controls may absorb genuine mechanical effects mediated by field position or score. The result is not a proof of no psychological momentum or no team-specific variation. No betting or production decision is implied.
