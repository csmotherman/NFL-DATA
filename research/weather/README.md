# PRIME NFL weather impact study — December 19, 2026

Research only; no production changes. Uses NFLverse per-season PBP files from 2010–2025. See https://github.com/nflverse/nflverse-data/releases/tag/pbp and https://nflfastr.com/reference/fast_scraper.html.

## Reproduce

From this directory with Python 3.12:
```bash
python -m pip install pandas numpy pyarrow scipy statsmodels scikit-learn
mkdir -p data
for season in $(seq 2010 2025); do
  curl -fL "https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_${season}.parquet" -o "data/pbp_${season}.parquet"
done
python weather_analysis.py
python weather_sensitivity.py
python weather_humidity.py
```

Do not commit raw PBP or generated weather_game_sample.parquet. All reported scores/plays are regulation-only, regular season. 4,175 games, 3,022 outdoor/open-roof, 2,826 with usable observed weather and lines; 2,661 outside 2020 for primary association models. 351,837 eligible scrimmage plays and 10,680 FGs including 2020. Temperature/wind are structured observations. Reported precipitation is extracted from the weather description before the temperature field; unknown is explicit, and "no reported precipitation" is not proof of dry conditions. Snow/ice is rare (37 games outside 2020). Field-goal attempts are 18–70 yards including blocked kicks.

## Method

Game-level OLS / opportunity-weighted WLS with HC3 robust CIs; controls for season, stadium, month, lagged prior-eight team offense/defense scoring (shrunk), and absolute closing spread. Sensitivity adds closing total (which may already incorporate weather); strict no-market sensitivity replaces absolute closing spread with absolute prior margin. Wind is piecewise linear with a knot at 15 mph; cold below 50°F and heat above 80°F. FG estimates control kick distance with game-clustered uncertainty, with a kicker fixed-effects sensitivity. Neutral play calls are regulation Q1–3 within one score; dropbacks include sacks and scrambles. Deep attempts travel 20+ air yards. Predictive Ridge models: train 2010–19, test 2021–25, 2020 excluded; paired game bootstrap uncertainty on RMSE gain. Weather conditions in the retrospective test are **observed**, not archived as-of forecasts, so forecast-realistic validation is still needed. Holdout weather data coverage varies across seasons (especially 2022); no missing weather is imputed. No claim of causality; multiple weather/outcome hypotheses are exploratory.

## Main findings

- Wind 5→20 mph, adjusted: total -3.04 pts (95% CI -4.62,-1.45), dropback EPA -0.034 (-0.056,-0.013), rushing EPA -0.008 (-0.024,+0.008), completions -1.08 pp (-1.80,-0.36), mean air yards -0.31, deep attempts -0.94 combined per game. Deep completion rate itself not convincingly lower after controls.
- Rain vs no reported precip: total -4.08 (-6.42,-1.74), pass EPA -0.045 (-0.071,-0.019), completion rate -2.60 pp (-3.68,-1.53), neutral dropback rate -2.21 pp, combined rush count +1.65. FG made percentage -3.88 pp after kick distance and other controls; -3.81 pp with kicker fixed effects. Rain and wind are observational effects, not independently guaranteed causal penalties.
- 65→25°F: dropback EPA -0.051 (-0.082,-0.020), completion -1.43 pp (-2.58,-0.28); total effect uncertain (-2.15 pts, CI -4.58,+0.28). Cold lost fumble association weak/exploratory. No clear adjusted deep completion effect. Snow count small and the surprising positive total association is not robust enough to deploy.
- Strict no-market combined wind 5→20 plus rain vs no reported precipitation: estimated -7.13 total pts (-9.88,-4.38), additive model contrast not causal or guaranteed and not evidence concerning specific games.
- Closing-total-adjusted wind effect -2.33 points; rain -3.09 points. Game margin effects for wind, cold, rain indistinguishable from zero; no generic home-weather adjustment.
- Strict no-market held-out score RMSE 13.350 → 13.219 (777 games; bootstrap gain CI +0.013,+0.248; improvement in each of five years). Completion rate RMSE 6.899 → 6.833 pp. With closing totals, score RMSE 12.844 → 12.787, gain CI crosses zero. Rushing and deep completion rate not improved, neutral play-call rate worsened. Distance/kicker-adjusted logistic FG forecast log loss 0.373669 → 0.374755, no detectable predictive benefit. Humidity added to the base-weather total model did not improve held-out RMSE.

## Decision

Prioritize wind/rain/temperature as candidate inputs into team scoring and completion probability. Test actual archived pregame forecasts (weather available at prediction timestamp), then test conditional transitions on prior-only cohorts, quantify incremental calibration against current PRIME forecast, and avoid double counting weather in score anchors and individual transitions. Keep rush EPA, deep completion, generic home-weather bonus, snow, humidity and FG overlays in research until they show prospective predictive benefit. A model may benefit from a small variable without supporting a huge multiplier; no production weather weights changed.

Sources: nflverse PBP, plus independent contextual research: Wharton Sports Analytics Journal (2022), https://wsb.wharton.upenn.edu/whether-weather-wind-speed-and-temperature-impacts-offensive-success-in-the-nfl/.
