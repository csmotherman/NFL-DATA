# NFL data integrity audit — December 13, 2026

## Verified from published main-branch outputs
- team_stats.csv: 32 unique teams, 388 team-game appearances (194 games), no blank cells, all six rank columns each have 32 unique values. DAL, NE, ARI, MIN have 13 games; others 12.
- team_state.csv: 32 rows, no blank cells, plausible rate ranges. This does not establish underlying correctness because missing source columns may be defaulted to zero.
- latest_predictions.csv: 15 games, spread/total candidate odds populated for each; no timestamp/book provenance in this file.
- latest_player_props.csv: 1,053 projection rows for 393 distinct players; 74 projections refer to the already-completed MIN-NE game. 904 projection rows NOT_LISTED, 75 LIMITED, 67 DNP, 7 OUT; 1,046 lack game report status. Counts are projection rows, not distinct players. latest_player_prop_edges.csv is empty.
- fantasy_epa_sos_report.json: fully completed/ingested week 13; team stats and player projections do not share the same week cutoff.

## Live-source audit
Run 49069441378: unit tests succeeded; nflverse parquet downloads succeeded; audit rejected 336 of 6,690 expected team-game tuples (6,354 matched; 336 schedule-only and 336 stats-only), on exact game ID/team/season/week/opponent match. Diagnostic run 49069640967 isolated all discrepancies to 2014–2019. Source team stats use LA/LAC/LV franchise keys, while historical schedules use STL/SD/OAK. 2020–2026 each reconciled exactly, including all 388 current-season team-game records. Affected rows by season: 2014 88, 2015 92, 2016 60, 2017 32, 2018 32, 2019 32. Week and season identifiers matched for records whose game/team keys matched. Explicit franchise normalization was added to the shadow branch, preserving original game IDs; normalized rerun must pass before promotion. This is a join-key defect, not evidence of 336 numerically incorrect box scores.

## Confirmed transformation weaknesses
1. nfl_edge.py build_team_game_stats: pass yards divided by dropbacks without accounting for sack yards; verify source sign before correcting net yards. Turnovers omit receiving fumbles lost. Core missing columns can default to zero. Opponent join lacks cardinality/completeness validation.
2. Source passing EPA is based on qb_epa, not necessarily full team play EPA; receiver lost fumble treatment differs. Combined pass/rush EPA is a defined proxy, not automatically standard all-play EPA. See https://nflfastr.com/articles/beginners_guide and https://nflreadr.nflverse.com/articles/dictionary_team_stats.html.
3. Rolling team rates equally weight games; raw season EPA is play-weighted and the two-way ridge adjustment is sensible for its defined target. Retain denominators and distinguish both definitions.
4. Explicit historical target-week runs use latest team state and full training rows; completed current-week games can be re-predicted. Player pipeline has similar cutoff issue and can ingest unverified/partial player rows.
5. Player pool uses last recorded team rather than verified active roster. Missing injury feed becomes NOT_LISTED/availability_ok=True. Distinguish unknown from confirmed available.
6. Prop lines join by normalized name and market only, ignoring event, kickoff and team; the advertised player-ID-only input also fails because player_name is accessed unconditionally. Require verified ID mapping, game ID and timestamp; reject ambiguous joins and expired events. Empty current prop edge output cause not verified.
7. Schedule/price grading reads a fresh schedule separately from prediction input; price consistency is not guaranteed. Week locking checks score presence rather than scheduled kickoff, and prevents locking remaining games after the first completed game. Store immutable per-game quote snapshots and independently grade after final.
8. Thursday-only scheduled refresh misses subsequent injury/odds and game results; push-triggered runs can change data cutoff. nflverse recommends Thursday for corrected stats but also updates schedules every five minutes and team/player stats after game days: https://nflreadr.nflverse.com/articles/nflverse_data_schedule.html.

## Proposed architecture (not deployed)
Single canonical versioned ingestion pass; season partitioned parquet, validate schedule and stats keys/coverage, reconcile official box scores, retain per-play numerators and denominators, derive point-in-time features. Store raw release metadata/hash, snapshot timestamp, last complete game, feature version and build ID. Rebuild historical features only on source/code changes; refresh current-season partition after game days and Thursday corrections. Refresh roster, odds and injury inputs independently of training. Run cheap inference per pregame update and publish compact JSON/CSV atomically after checks; keep PBP and historical model artifacts off Vercel. Benchmark runtime and data transfer before/after; no measured speedup yet.

Do not promote the shadow challenger or certify production data until raw reconciliation and source comparisons pass. No main-branch outputs changed by this audit.
