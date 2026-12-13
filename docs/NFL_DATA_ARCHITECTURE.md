# NFL data architecture — inventory before modeling

## Decision
Pause promotion of the possession simulator. Its prototype lives on feature/possession-simulator, not main. This branch is for understanding the data, definitions, joins and availability. It must not change current production predictions.

## Data grains and keys
- Game: canonical game_id, regular/postseason separated, score and kickoff from schedules.
- Play: game_id + play_id (validate drive as additional key if needed). Preserve original IDs. Normalize aliases only in team fields. Retain administrative events separately from legal snaps.
- Drive: game_id + corrected drive identifier after checking possession, half boundaries, special teams, scoring reconciliation; drive-level columns repeated on each play must never be summed across rows.
- Player-game: game_id + GSIS player ID + team. No name-only joins.
- Player-play: multiple roles per play (passer, target, rusher, defenders); not a single player column. Do not assume unidentified participant is absent.
- Charted play: FTN game/play keys map to nflverse game/play keys; measure match coverage before left joining. Null charting means unknown, not false.
- Pregame snapshot: timestamp, season/week, game ID, active roster, depth chart, injury status, quote source/time; historical actual starters are not equivalent to pregame availability.
- Team/player features: as-of date/kickoff and version, numerator/denominator, observation count, source coverage and window; retain raw and opponent-adjusted rates separately.

## Field inventory
Run `python src/data_inventory.py --start 2014 --end 2026`. It enumerates actual schema, types, definitions, example observed values, non-null counts, applicable-population coverage, zeros, distinct counts, numeric extrema and current PBP module selection. Missing sources and definitions are reported. The full upstream dictionary is joined by exact name; uncertain modeling roles remain quarantined. A second pass must review all unclassified fields. Coverage on drive/game fields currently uses repeated play rows; validate unique-grain coverage separately.

Authoritative sources:
- https://nflreadr.nflverse.com/articles/dictionary_pbp.html
- https://nflreadr.nflverse.com/articles/dictionary_ftn_charting.html
- https://nflreadr.nflverse.com/articles/dictionary_participation.html
- https://nflreadr.nflverse.com/articles/nflverse_data_schedule.html
- https://nflreadr.nflverse.com/articles/ (other dictionaries)

## Feature contracts to review (not approved model inputs yet)

| Domain | Candidate derived quantities | Eligible observations / denominator | Risks |
|---|---|---|---|
| Passing | completion, CPOE, depth/direction, YAC, QB EPA, sacks, hits | official attempts, identified targets, completions, dropbacks as appropriate | sacks not attempts; QB hits not pressure; air yards missing on non-targets |
| Rushing | yards, EPA, success, gap, direction, explosives | designed runs, separately scrambles; exclude kneels | missing gap not middle; distinguish official carries and designed runs |
| Situational | third/fourth conversion, red-zone TD, short/long distance | legal opportunities, distinct possessions for trips | distinguish conversions on penalty; avoid duplicated trip counts |
| Coaching | pass rate, PROE, neutral pass rate, shotgun/no-huddle | eligible snaps; explicit score/time filters | actual observed calls are outcomes, not pre-snap inputs |
| Tempo | seconds between snaps, plays/drive, drives/game, TOP | adjacent valid plays in same possession; half clock | stoppages, quarter boundaries, replay, kneels, end-half, OT |
| Drives | TD/FG/punt/turnover, starting field, points/drive | unique completed drives | defensive scores, return scores, conversions, safeties, missed FG, end-half |
| Defense | EPA allowed, success allowed, sacks, takeaways, explosive allowed | opponent offensive opportunities | sign direction; opponent strength; game-state composition |
| Personnel | QB with-team and career splits, target shares, snap shares | identified player and eligible role | current roster vs historical roster; small samples; replacements |
| FTN | motion, play action, screens, RPO, blitz, pass rushers, box counts | matched and charted plays; field-specific denominator | 2022+, field availability varies; missing is unknown |
| Special teams | FG conversion by distance, punt net and field position, returns | corresponding legal kick attempts | blocks, penalties, rule-era changes |
| Penalties | accepted penalty rate, yards, automatic first downs | appropriate snaps or events | declined/offsetting penalties and no-plays |
| Market | spread, total, prices, CLV | verified book and time | closing price leakage; no invented quotes |

## Data availability and leakage
PBP and team/player stats update after game days with later corrections. FTN charting is supplementary, starting 2022. Participation from 2023 onward is released after postseason; don't use it as a current-season input. Depth chart source/schema changed in 2025. Validate actual availability per season rather than assume documentation implies completeness. Freeze every training row at its forecast timestamp; week-frozen is a conservative first approximation but rescheduled games require chronological verification. Never expose same-play outcomes, terminal-drive values, final scores or later quotes to pregame models. Derived expected points/WP are model outputs, not ground truth.

## Approval gates
1. All required sources loaded; report unavailable optional sources.
2. Field definitions and units reviewed; unreviewed fields quarantined.
3. Key cardinality, cross-source match rates, duplicate rows, score reconciliation, temporal coverage documented.
4. Explicit play masks, denominators and minimum sample sizes agreed for each feature.
5. Stable season-partitioned compact feature tables with source version and as-of cutoff.
6. Compare feature families in chronological holdouts; only then design simulator components.
7. Validate output targets (score, margin, pace, drives, volume) against simple baselines, then assess uncertainty and betting performance separately.

No modeling advantage has been established by this catalog. Do not merge the simulator on the strength of a richer schema alone.
