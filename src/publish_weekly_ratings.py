"""Publish cutoff-safe NFL team ratings and actual single-week EPA performance.

Cumulative snapshots refit the existing production EPA model on games <= week.
Weekly performances use ONLY that week's actual play efficiency, corrected
against opponent effects estimated strictly BEFORE the week. Week 1 has no
current-season opponent information, so its weekly performance is unadjusted
for opponents. Byes and missing data remain unranked, never zeros.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import pandas as pd

from data_contract import normalize_teams, validate_team_rows
from team_ratings import build_adjusted_epa_table, safe_div

TEAMS = frozenset("ARI ATL BAL BUF CAR CHI CIN CLE DAL DEN DET GB HOU IND JAX KC LA LAC LV MIA MIN NE NO NYG NYJ PHI PIT SEA SF TB TEN WAS".split())
COMPONENTS = ("play", "pass", "rush")
METRICS = ("overall", "offense", "defense", "passOff", "rushOff", "passDef", "rushDef")
SCHEMA = "prime-team-ratings-history-v1"


def regular_schedule(schedule, season):
    s = normalize_teams(schedule)
    s = s.loc[s.season.eq(season) & s.game_type.eq("REG")].copy()
    if s.empty or s.game_id.duplicated().any():
        raise ValueError("Missing or duplicate regular-season schedule")
    if set(s.home_team) | set(s.away_team) != TEAMS:
        raise ValueError("Expected all 32 current NFL franchises")
    if s[["home_score", "away_score"]].notna().sum(axis=1).eq(1).any():
        raise ValueError("Schedule has only one final score for a game")
    return s


def source_team_games(stats, schedule, season):
    """Prepare the same EPA inputs as nfl_edge.build_team_game_stats, with
    explicit stats-lag handling. Only complete, paired final games are usable.
    """
    s = regular_schedule(schedule, season)
    raw = normalize_teams(stats)
    raw = raw.loc[raw.season.eq(season) & raw.season_type.eq("REG")].copy()
    if raw.duplicated(["game_id", "team"]).any():
        raise ValueError("Duplicate source team-game row")
    final = s.loc[s.home_score.notna() & s.away_score.notna()]
    raw = raw.loc[raw.game_id.isin(final.game_id)]
    sizes = raw.groupby("game_id").size()
    if sizes.gt(2).any():
        raise ValueError("Unexpected number of team rows per game")
    paired = sizes.index[sizes.eq(2)]
    usable = final.loc[final.game_id.isin(paired)]
    raw = validate_team_rows(raw, usable)
    g = raw[["season", "week", "team", "opponent_team", "game_id"]].copy()
    dropbacks = pd.to_numeric(raw.attempts) + pd.to_numeric(raw.sacks_suffered)
    carries = pd.to_numeric(raw.carries)
    g["off_plays"] = dropbacks + carries
    g["off_pass_rate"] = safe_div(dropbacks, g.off_plays)
    g["off_pass_epa_db"] = safe_div(raw.passing_epa, dropbacks)
    g["off_rush_epa_att"] = safe_div(raw.rushing_epa, carries)
    return g, s


def baseline(table, comp):
    return float(np.mean(np.r_[table[f"adj_off_epa_per_{comp}"], table[f"adj_def_epa_per_{comp}_allowed"]]))


def rating_values(off, defense):
    values = {
        "offense": float(off["play"]), "defense": float(defense["play"]),
        "overall": float(off["play"] + defense["play"]),
        "passOff": float(off["pass"]), "rushOff": float(off["rush"]),
        "passDef": float(defense["pass"]), "rushDef": float(defense["rush"]),
    }
    if not all(np.isfinite(v) for v in values.values()):
        raise ValueError("Non-finite rating")
    return values


def cumulative_rows(table):
    if len(table) != table.team.nunique() or not set(table.team).issubset(TEAMS) or table.empty:
        raise ValueError("Invalid cumulative league sample")
    ref = {c: baseline(table, c) for c in COMPONENTS}
    out = []
    for r in table.to_dict("records"):
        off = {c: 100 * (r[f"adj_off_epa_per_{c}"] - ref[c]) for c in COMPONENTS}
        de = {c: 100 * (ref[c] - r[f"adj_def_epa_per_{c}_allowed"]) for c in COMPONENTS}
        out.append({"team": r["team"], "games": int(r["games"]), **rating_values(off, de)})
    out.extend({"team": team, "games": 0, "status": "no_data"} for team in TEAMS - set(table.team))
    return sorted(out, key=lambda x: x["team"])


def observed_rates(games):
    g = games.copy()
    g["play_weight"] = g.off_plays
    g["pass_weight"] = g.off_plays * g.off_pass_rate
    g["rush_weight"] = g.off_plays - g.pass_weight
    g["pass"] = g.off_pass_epa_db
    g["rush"] = g.off_rush_epa_att
    g["play"] = (g["pass"] * g.pass_weight + g["rush"] * g.rush_weight) / g.play_weight
    for c in COMPONENTS:
        if not np.isfinite(g[c]).all() or not g[f"{c}_weight"].gt(0).all():
            raise ValueError("Invalid EPA or play denominator")
    return g


def weekly_rows(games, schedule, prior):
    observed = observed_rates(games)
    indexed = observed.set_index(["game_id", "team"], verify_integrity=True)
    if prior is None:
        reference = {c: float(np.average(observed[c], weights=observed[f"{c}_weight"])) for c in COMPONENTS}
    else:
        reference = {c: baseline(prior, c) for c in COMPONENTS}
        prior = prior.set_index("team", verify_integrity=True)
    out = []
    rated = set(observed.game_id)
    for game in schedule.itertuples(index=False):
        for team, opponent, pts, allowed, home in (
            (game.home_team, game.away_team, game.home_score, game.away_score, True),
            (game.away_team, game.home_team, game.away_score, game.home_score, False),
        ):
            entry = {"team": team, "games": 0, "opponent": opponent, "home": home}
            if game.game_id not in rated:
                entry["status"] = "pending_stats" if pd.notna(pts) and pd.notna(allowed) else "not_played"
            else:
                a, d = indexed.loc[(game.game_id, team)], indexed.loc[(game.game_id, opponent)]
                if prior is None or opponent not in prior.index:
                    expected_off = expected_allowed = reference
                else:
                    expected_off = {c: float(prior.loc[opponent, f"adj_def_epa_per_{c}_allowed"]) for c in COMPONENTS}
                    expected_allowed = {c: float(prior.loc[opponent, f"adj_off_epa_per_{c}"]) for c in COMPONENTS}
                off = {c: 100 * (float(a[c]) - expected_off[c]) for c in COMPONENTS}
                de = {c: 100 * (expected_allowed[c] - float(d[c])) for c in COMPONENTS}
                entry.update({"games": 1, "status": "played", "pointsFor": int(pts), "pointsAgainst": int(allowed),
                              "rawOff": float(a["play"]), "rawDef": float(d["play"]),
                              "opponentAdjusted": bool(prior is not None and opponent in prior.index),
                              "offPlays": int(a["play_weight"]), "defPlays": int(d["play_weight"]),
                              **rating_values(off, de)})
            out.append(entry)
    seen = {r["team"] for r in out}
    if len(seen) != len(out):
        raise ValueError("Multiple games for a team in one week")
    out.extend({"team": team, "games": 0, "status": "bye"} for team in TEAMS - seen)
    return sorted(out, key=lambda r: r["team"])


def build_weekly_history(team_games, schedule, season):
    s = regular_schedule(schedule, season)
    g = normalize_teams(team_games)
    g = g.loc[g.season.eq(season) & g.game_id.isin(s.game_id)].copy()
    if g.empty or g.duplicated(["game_id", "team"]).any():
        raise ValueError("Missing or duplicate team-game evidence")
    final = s.loc[s.home_score.notna() & s.away_score.notna()]
    if not g.game_id.isin(final.game_id).all():
        raise ValueError("Nonfinal game included in ratings")
    expected = pd.concat([
        final[["game_id", "week", "home_team", "away_team"]].rename(columns={"home_team": "team", "away_team": "opponent_team"}),
        final[["game_id", "week", "away_team", "home_team"]].rename(columns={"away_team": "team", "home_team": "opponent_team"}),
    ], ignore_index=True)
    keys = ["game_id", "week", "team", "opponent_team"]
    matched = expected.loc[expected.game_id.isin(g.game_id)].merge(g[keys], on=keys, how="outer", indicator=True, validate="one_to_one")
    if not matched._merge.eq("both").all():
        raise ValueError("Team-game coverage reconciliation failed")
    observed_rates(g)
    snapshots = []
    ranges = []
    prior = None
    for week in range(1, int(g.week.max()) + 1):
        slate = s.loc[s.week.eq(week)]
        this = g.loc[g.week.eq(week)]
        if this.empty:
            raise ValueError(f"No rated games in week {week} before data cutoff")
        through = g.loc[g.week.le(week)]
        fit = build_adjusted_epa_table(through, season)
        cumulative = cumulative_rows(fit)
        weekly = weekly_rows(this, slate, prior)
        rated_games = this.game_id.nunique()
        final_games = int((slate.home_score.notna() & slate.away_score.notna()).sum())
        snapshots.append({
            "week": week, "scheduledGames": int(len(slate)), "finalGames": final_games,
            "ratedGames": int(rated_games), "cumulativeGames": int(through.game_id.nunique()),
            "cumulative": cumulative, "weekly": weekly,
            "weeklyOpponentAdjusted": prior is not None,
        })
        for start in range(1, week + 1):
            sample = through.loc[through.week.ge(start)]
            rows = cumulative if start == 1 else cumulative_rows(build_adjusted_epa_table(sample, season))
            range_slate = s.loc[s.week.between(start, week)]
            ranges.append({"startWeek": start, "endWeek": week,
                           "ratedGames": int(sample.game_id.nunique()),
                           "scheduledGames": int(len(range_slate)),
                           "finalGames": int((range_slate.home_score.notna() & range_slate.away_score.notna()).sum()),
                           "ratings": rows})
        prior = fit
    return {"schema": SCHEMA, "season": int(season),
            "generatedAt": datetime.now(timezone.utc).isoformat(), "weeks": snapshots, "ranges": ranges}


def publish_weekly_history(team_games, schedule, season, path):
    data = build_weekly_history(team_games, schedule, season)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        previous = json.loads(path.read_text())
        if previous.get("schema") == SCHEMA:
            if previous.get("season",0) > season:
                raise ValueError("Refusing to overwrite a newer season")
            if previous.get("season") == season:
                old = previous["weeks"]
                new = data["weeks"]
                if len(new)<len(old) or any(n["ratedGames"]<o["ratedGames"] or n["finalGames"]<o["finalGames"] for n,o in zip(new,old)):
                    raise ValueError("Refusing to publish regressed game coverage")
                if old == new and previous.get("ranges") == data["ranges"]:
                    return previous
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n")
    temp.replace(path)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--season", type=int, required=True)
    parser.add_argument("--team-stats", type=Path, required=True)
    parser.add_argument("--schedule", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/team_ratings_history.json"))
    args = parser.parse_args()
    g, s = source_team_games(pd.read_csv(args.team_stats), pd.read_csv(args.schedule, low_memory=False), args.season)
    history = publish_weekly_history(g, s, args.season, args.output)
    last = history["weeks"][-1]
    print(f"Published {len(history['weeks'])} weeks, {last['cumulativeGames']} rated games; latest week {last['ratedGames']}/{last['scheduledGames']} games.")


if __name__ == "__main__":
    main()
