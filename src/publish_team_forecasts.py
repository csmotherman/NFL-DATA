"""Publish independent team matchup forecasts, separate from betting and fantasy.
Reuse the established production rolling feature definitions and score regressors.
No simulated win probabilities, market decisions or QB availability claims.
"""
from pathlib import Path
import argparse,json
from datetime import datetime,timezone
import numpy as np
import pandas as pd
from nfl_edge import (START_SEASON,configure_cache,load_data,normalize_schedule,
    build_team_game_stats,add_pregame_rolling,latest_team_state,build_adjusted_epa_table,
    build_historical_dataset,BlendRegressor,build_upcoming_features,matchup_metrics,infer_target_week)
from data_contract import before_week

def publish_existing(out):
    """Use the already-produced independent predictions, without retraining."""
    report=json.loads((out/"model_report.json").read_text())
    g=pd.read_csv(out/"latest_predictions.csv")
    season=int(report["current_season"]);week=int(report["target_week"])
    if g.empty or g.game_id.duplicated().any() or not (g.season.eq(season)&g.week.eq(week)).all():raise ValueError("Inconsistent published prediction snapshot")
    g["model_home_score"]=(g.independent_total+g.independent_home_margin)/2
    g["model_away_score"]=(g.independent_total-g.independent_home_margin)/2
    g["model_total"]=g.independent_total;g["model_home_margin"]=g.independent_home_margin
    if not np.isfinite(g[["model_home_score","model_away_score"]]).all().all() or (g[["model_home_score","model_away_score"]]<0).any().any():raise ValueError("Invalid published scores")
    fields=["game_id","season","week","gameday","gametime","home_team","away_team","model_home_score","model_away_score","model_home_margin","model_total"]
    result=dict(schema_version=1,season=season,week=week,generated_at_utc=report["generated_at_utc"],method="Independent team model (ridge + gradient boosting)",training_games=report["historical_training_games_final_fit"],limitations="Prior-week completed games only; no injury, QB availability or weather adjustment. Expected scores, not simulated probabilities.",games=json.loads(g[[k for k in fields if k in g]].to_json(orient="records")))
    tmp=out/"team_game_forecasts.json.tmp";tmp.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n");tmp.replace(out/"team_game_forecasts.json")

def main():
    p=argparse.ArgumentParser();p.add_argument("--season",type=int);p.add_argument("--from-published",action="store_true");p.add_argument("--week",type=int);p.add_argument("--output-dir",default="outputs");a=p.parse_args()
    if a.from_published:publish_existing(Path(a.output_dir));return
    if a.season is None:p.error("--season is required unless --from-published is used")
    configure_cache(Path(".nfl_cache"))
    stats,schedules=load_data(list(range(START_SEASON,a.season+1)))
    schedules=normalize_schedule(schedules)
    week=infer_target_week(schedules,a.season,a.week)
    completed=schedules.loc[schedules.home_score.notna()&schedules.away_score.notna()]
    completed=before_week(completed,a.season,week)
    team=build_team_game_stats(stats.loc[stats.game_id.isin(completed.game_id)],completed)
    team=team.loc[team.points_for.notna()&team.points_against.notna()]
    if team.duplicated(["game_id","team"]).any():raise ValueError("Duplicate team games")
    if len(team)!=2*len(completed):raise ValueError("Incomplete historical team-game coverage")
    state=latest_team_state(team)
    ratings=build_adjusted_epa_table(team,a.season)
    training,cols=build_historical_dataset(completed,add_pregame_rolling(team))
    g=matchup_metrics(build_upcoming_features(schedules,state,a.season,week,cols))
    if g.empty or g.game_id.duplicated().any():raise ValueError("Invalid upcoming coverage")
    for target,out in (("target_margin","model_home_margin"),("target_total","model_total")):
        g[out]=BlendRegressor().fit(training[cols],training[target]).predict(g[cols])
    g["model_home_score"]=(g.model_total+g.model_home_margin)/2
    g["model_away_score"]=(g.model_total-g.model_home_margin)/2
    if not np.isfinite(g[["model_home_score","model_away_score"]]).all().all() or (g[["model_home_score","model_away_score"]]<0).any().any():raise ValueError("Invalid score forecasts")
    if len(ratings)!=32:raise ValueError("Incomplete team ratings")
    g["gameday"]=pd.to_datetime(g.gameday).dt.strftime("%Y-%m-%d")
    fields=["game_id","season","week","gameday","gametime","home_team","away_team","model_home_score","model_away_score","model_home_margin","model_total","home_pass_matchup","away_pass_matchup","home_run_matchup","away_run_matchup","home_proj_plays","away_proj_plays"]
    records=json.loads(g[[k for k in fields if k in g]].to_json(orient="records"))
    result=dict(schema_version=1,season=a.season,week=week,generated_at_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),method="Independent team model (ridge + gradient boosting)",training_games=len(training),completed_current_season_games=int(completed.season.eq(a.season).sum()),limitations="Prior-week completed games only; no injury, QB availability or weather adjustment. Expected scores, not simulated probabilities.",games=records)
    out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True)
    (out/"team_game_forecasts.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    ratings.to_csv(out/"team_stats.csv",index=False);state.to_csv(out/"team_state.csv",index=False)
    print("TEAM_FORECAST",json.dumps(result),flush=True)
if __name__=="__main__":main()
