"""Shared data contracts for NFL models. Stable franchise IDs, no future rows."""
from __future__ import annotations
import pandas as pd
import numpy as np
from datetime import datetime, timezone

ALIASES = {"STL":"LA","SD":"LAC","OAK":"LV"}

def normalize_teams(frame):
    out=frame.copy()
    for field in ("team","opponent_team","home_team","away_team"):
        if field in out:
            out[field]=out[field].replace(ALIASES)
    return out

def before_week(frame, season, week):
    return frame.loc[(frame.season<season)|((frame.season==season)&(frame.week<week))].copy()

def kickoff_utc(schedule):
    date=pd.to_datetime(schedule["gameday"],errors="coerce").dt.strftime("%Y-%m-%d")
    time=schedule.get("gametime",pd.Series("",index=schedule.index)).fillna("").astype(str)
    # Missing kickoff is unknown, not midnight or an invented timestamp.
    local=pd.to_datetime(date+" "+time,errors="coerce",format="%Y-%m-%d %H:%M")
    return local.dt.tz_localize("America/New_York",ambiguous="NaT",nonexistent="NaT").dt.tz_convert("UTC")

def upcoming_games(schedule, now=None):
    now=pd.Timestamp(now if now is not None else datetime.now(timezone.utc))
    if now.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    kick=kickoff_utc(schedule)
    # If time is unavailable, future calendar dates are safe for projection
    # only, but never for locking a quote.
    date=pd.to_datetime(schedule.gameday,errors="coerce").dt.normalize()
    today=now.tz_convert("America/New_York").tz_localize(None).normalize()
    future=kick.gt(now)|(kick.isna()&date.gt(today))
    return schedule.loc[future & schedule.home_score.isna() & schedule.away_score.isna()].copy()

def validate_team_rows(stats, schedule):
    """Exact two-team coverage of completed games and no hidden zero defaults."""
    keys=["game_id","team"]
    required={"game_id","team","opponent_team","season","week","attempts","completions",
              "passing_yards","passing_epa","sacks_suffered","sack_yards_lost",
              "passing_first_downs","passing_interceptions","carries","rushing_yards",
              "rushing_epa","rushing_first_downs","rushing_fumbles_lost",
              "receiving_fumbles_lost","sack_fumbles_lost"}
    if required-set(stats):
        raise ValueError(f"Required team statistics missing: {sorted(required-set(stats))}")
    if schedule.game_id.isna().any() or schedule.game_id.duplicated().any():
        raise ValueError("Invalid schedule game IDs")
    completed=schedule.loc[schedule.home_score.notna()&schedule.away_score.notna()]
    if (completed.home_score.lt(0)|completed.away_score.lt(0)).any():
        raise ValueError("Negative score")
    for field,expected in (("result",completed.home_score-completed.away_score),
                           ("total",completed.home_score+completed.away_score)):
        if field in completed:
            valid=completed[field].notna()
            if not np.allclose(completed.loc[valid,field],expected[valid]):
                raise ValueError(f"Schedule {field} mismatch")
    expected=pd.concat([
        completed[["game_id","season","week","home_team","away_team"]].rename(columns={"home_team":"team","away_team":"opponent_team"}),
        completed[["game_id","season","week","away_team","home_team"]].rename(columns={"away_team":"team","home_team":"opponent_team"})],ignore_index=True)
    actual=stats.loc[stats.game_id.isin(completed.game_id)].copy()
    if actual.duplicated(keys).any():
        raise ValueError("Duplicate team-game rows")
    cols=["game_id","team","opponent_team","season","week"]
    check=expected.merge(actual[cols],on=cols,how="outer",indicator=True,validate="one_to_one")
    if not check["_merge"].eq("both").all():
        raise ValueError(f"Team-game reconciliation failed: {check['_merge'].value_counts().to_dict()}")
    for col in required-set(cols):
        a=pd.to_numeric(actual[col],errors="coerce")
        if not np.isfinite(a).all():
            raise ValueError(f"Missing/nonfinite team statistic: {col}")
        if col not in ("passing_yards","rushing_yards","passing_epa","rushing_epa","sack_yards_lost") and a.lt(0).any():
            raise ValueError(f"Negative count: {col}")
    if actual.completions.gt(actual.attempts).any():
        raise ValueError("Completions exceed attempts")
    return actual

def net_pass_yards(gross, sack_loss):
    # Source is yards lost; abs also handles historical signed conventions.
    return gross-sack_loss.abs()

def rolling_weights(feature, frame):
    """Explicit rate denominators; point/volume metrics retain game weighting."""
    side="def" if feature.startswith("def_") else "off"
    suffix=feature[len(side)+1:]
    if suffix.endswith("_allowed"): suffix=suffix[:-8]
    if suffix=="turnover_rate_forced": suffix="turnover_rate"
    if suffix=="pass_rate_faced": suffix="pass_rate"
    if suffix in ("pass_epa_db","pass_yd_db","sack_rate","pass_fd_rate"): key=f"{side}_dropbacks"
    elif suffix in ("rush_epa_att","rush_yd_att","rush_fd_rate"): key=f"{side}_carries"
    elif suffix in ("completion_rate","cpoe"): key=f"{side}_attempts"
    elif suffix in ("turnover_rate","pass_rate"): key="def_plays_faced" if side=="def" else "off_plays"
    else: return pd.Series(1.,index=frame.index)
    return frame.get(key,pd.Series(1.,index=frame.index))
