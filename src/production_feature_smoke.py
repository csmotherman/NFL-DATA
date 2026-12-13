"""Live-data smoke test for production feature assembly, without retraining."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import pandas as pd
from nfl_edge import (load_data,normalize_schedule,build_team_game_stats,
                      add_pregame_rolling,latest_team_state,build_historical_dataset,
                      build_upcoming_features,configure_cache)
from player_props import (load_player_data,add_schedule_context,add_player_usage_features,
                          latest_player_state,reconcile_roster,add_upcoming_context,
                          attach_injury_flags,load_current_injuries)
from data_contract import before_week

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--season",type=int,required=True)
    p.add_argument("--week",type=int,required=True)
    p.add_argument("--output-dir",default="outputs/shadow_v2")
    a=p.parse_args()
    configure_cache(Path(".nfl_cache"))
    years=[a.season-1,a.season]
    raw,s=load_data(years)
    s=normalize_schedule(s)
    tg=build_team_game_stats(raw,s)
    previous=before_week(tg,a.season,a.week)
    pre=add_pregame_rolling(tg)
    hist,cols=build_historical_dataset(s,pre)
    hist=before_week(hist,a.season,a.week)
    state=latest_team_state(previous)
    live=build_upcoming_features(s,state,a.season,a.week,cols)
    players=load_player_data(years)
    completed=s.loc[s.home_score.notna()&s.away_score.notna(),"game_id"]
    players=before_week(players.loc[players.game_id.isin(completed)],a.season,a.week)
    if players.duplicated(["game_id","player_id","team"]).any():
        raise ValueError("Duplicate player game keys")
    players=add_player_usage_features(add_schedule_context(players,s))
    ps=reconcile_roster(latest_player_state(players,a.season),a.season,a.week)
    upcoming=add_upcoming_context(ps,state,s,a.season,a.week)
    upcoming=attach_injury_flags(upcoming,load_current_injuries(a.season,a.week))
    if not upcoming.game_id.isin(live.game_id).all():
        raise ValueError("Player predictions do not match live game board")
    if upcoming.empty:
        raise ValueError("No verified upcoming player rows")
    report={"season":a.season,"week":a.week,"team_rows":len(tg),"historical_games":len(hist),
            "live_games":len(live),"roster_verified_players":int(ps.player_id.nunique()),
            "upcoming_players":int(upcoming.player_id.nunique()),
            "availability_flags":upcoming.availability_flag.value_counts().to_dict(),
            "live_missing_feature_cells":int(live[cols].isna().sum().sum()),
            "scope":"Feature assembly only, not end-to-end production retraining or live quote credential test"}
    path=Path(a.output_dir);path.mkdir(parents=True,exist_ok=True)
    (path/"production_feature_smoke.json").write_text(json.dumps(report,indent=2,default=int)+"\n")
    print(report,flush=True)

if __name__=="__main__":
    main()
