# Derived metric contracts — candidate research definitions, v0.1

These are specifications for future feature engineering, not claims that a feature is predictive. Preserve counts/sums (sufficient statistics) and as-of timestamps. A ratio with a zero denominator is null. A missing charting observation is unknown, not zero. Every numerator must be evaluated within its own eligible denominator; report coverage separately. Historical aggregation uses only games completed and available before cutoff.

| Metric ID | Grain / population | Numerator or outcome | Denominator | Key exclusions / cautions |
|---|---|---|---|---|
| offense_epa_per_play | team/game, legal scrimmage | sum of observed epa | plays with valid epa | No-play, kneel, spike separate; penalty events require dedicated policy |
| dropback_epa | QB/team/game, dropback | sum of epa | valid EPA dropbacks | Include sacks and scrambles; not official pass attempts |
| qb_attributed_epa | QB/game, attributed dropback | sum of qb_epa | valid QB EPA dropbacks | Attribution differs from team EPA; preserve identified-QB coverage |
| completion_rate | QB/game, official attempts | completed attempts | attempts with known completion | Sacks and scrambles not attempts; spikes tracked separately |
| cpoe_pp | QB/game, modeled attempts | sum of cpoe | non-null cpoe attempts | Percentage points; do not divide again by 100 unless converting units |
| target_depth_mean | QB/receiver/game, identified target | sum of air_yards | targets with depth | Signed values; retain behind-LOS separately |
| target_depth_share | QB/team/game, identified target | depth-bin count | targets with depth | bins <0, 0–9, 10–19, 20+ yards; no sacks |
| target_direction_share | QB/team/game, identified target | direction count | targets with known direction | left/middle/right; missing not middle |
| target_epa_by_depth_direction | QB/team/game, identified target | sum of epa in bin | targets in bin with known epa | Not dropback EPA; sparse cell shrinkage |
| yac_over_expected | receiver/game, completions | sum(actual YAC − expected YAC) | completions with both values | Expected YAC is an upstream model, not observed truth |
| designed_rush_epa | RB/team/game, designed run | sum of epa | designed runs with EPA | Exclude scrambles and kneels; QB designed rush included |
| run_gap_share | team/game, designed run | gap/direction count | runs with known gap/direction | Middle gap can be structurally null; inspect before combining |
| explosive_dropback_rate | team/game, dropback | yards_gained ≥20 | valid yards dropbacks | Define scramble inclusion explicitly |
| explosive_run_rate | team/game, designed run | yards_gained ≥10 | valid yards designed runs | Same mask on defense |
| success_rate | team/game, legal scrimmage | epa >0 | valid epa snaps | Different from down-and-distance success |
| qb_hit_rate | defense/team/game, dropback | qb_hit=1 | known qb_hit dropbacks | Recorded hits are not all pressures |
| sack_rate | QB/team/game, dropback | sacks | dropbacks with known sack flag | Keep offensive and defensive rates separate |
| interception_rate | QB/team/game, attempt | interceptions | attempts with known interception | Denominator differs from turnover per drive |
| neutral_dropback_rate | team/game, neutral scrimmage | dropbacks | eligible scrimmage | Define abs score diff ≤7, half clock >120s; sensitivity test |
| proe_pp | team/game, modeled scrimmage | sum of pass_oe | non-null pass_oe | Confirm unit and upstream mask; not independent of xpass |
| shotgun_rate | team/game, scrimmage | shotgun=1 | known shotgun flag | Not comprehensive formation charting |
| no_huddle_rate | team/game, scrimmage | no_huddle=1 | known flag | Not clock tempo itself |
| third_down_conversion | team/game, third down | converted opportunities | eligible conversion opportunities | Explicit treatment of automatic first downs and penalties |
| red_zone_td_rate | team/game, drive | drives with offensive TD | drives entering opponent 20 | Count drives once; exclude defensive TD |
| points_per_offensive_drive | team/game, drive | offensive scoring points | eligible offensive possessions | PAT policy, special teams, end-half and safety separate |
| drive_outcome_share | team/game, drive | outcome count | eligible classified possessions | TD/FG/punt/turnover/missed FG/downs/end half; unknown explicit |
| offensive_plays_per_drive | team/game, drive | eligible scrimmage plays | eligible drives | Kneels and spikes separately reported |
| seconds_between_snaps | team/game, consecutive valid snaps | elapsed game clock | valid same-drive intervals | Quarter boundaries, stoppages, halftime and OT separate |
| motion_rate | FTN-matched scrimmage | is_motion true | non-null charted motion | Report match coverage and charted sample; 2022+ |
| play_action_epa | FTN-matched dropback | sum of EPA on play action | charted play-action dropbacks with EPA | Compare like situations, not causal estimate |
| blitz_rate | FTN-matched dropback | n_blitzers >0 | valid n_blitzers dropbacks | Blitz definition source-specific; distinct from rushers ≥5 |
| pass_rushers_mean | FTN-matched dropback | sum n_pass_rushers | valid observations | Preserve distribution, not only average |
| pressure_rate | participation-matched dropback | was_pressure true | known was_pressure | Not available current 2026; no hit proxy silently substituted |
| time_to_throw_mean | participation-matched attempt | sum time_to_throw | valid measured attempts | Historical only where coverage exists |
| coverage_epa | participation-matched dropback | EPA by coverage label | valid EPA plays in known label | Historical research; sparse categories; not current week charting |
| field_goal_success | kicker/game, FG attempt | made FGs | valid attempts by distance | Exclude null outcomes, include blocks separately; weather era |
| penalty_rate | team/game, opportunity | accepted penalty events | explicitly defined opportunities | Penalty flag alone may include no-plays; separate event vs play rate |

## Feature families and acceptance
For each family: (1) implement explicit masks, (2) synthetic regression tests including zero/null/penalties, (3) compare totals to source team/player box scores where equivalent, (4) quantify season and role coverage, (5) assign minimum sample thresholds based on stability, (6) compare season and rolling windows without current-game leakage. Defensive values are production allowed, lower is better for positive offensive EPA. Opponent adjustment is a separate fitted transformation; never rewrite raw rates.

## Analysis before modeling
- Plot within-player and within-team variation and sample reliability; examine shifts when quarterbacks or coaches change.
- Examine correlation and redundancy between EPA, success, yards, first downs, xpass/PROE, and market-implied metrics; do not count duplicated signals as independent.
- Separate descriptive matchup splits from causal interpretations; e.g., blitz performance is selected by opponent, down and distance.
- Quantify stability and forecast value of team, opponent, QB, role and situation components on future games.
- Evaluate coverage-conditioned FTN features on the identical 2022+ sample versus PBP-only baselines; historical participation research separate from deployable features.
- Only choose possession/play model architecture after these tests.
