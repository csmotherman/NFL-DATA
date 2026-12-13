"""QB-conditional matchup forecasts. Actual historical starter is a conditional
scenario, not proof that the starter was known at a particular betting time."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from data_contract import before_week,upcoming_games,normalize_teams
from nfl_edge import (load_data,normalize_schedule,build_team_game_stats,add_pregame_rolling,
    latest_team_state,build_historical_dataset,build_upcoming_features,infer_target_week,configure_cache)
from snapshot_loader import player_stats
import nflreadpy as nfl

def qb_history(players):
    p=players.loc[players.position.eq("QB")].copy()
    p["db"]=pd.to_numeric(p.attempts,errors="coerce")+pd.to_numeric(p.sacks_suffered,errors="coerce")
    p=p.loc[p.db.gt(0)&p.passing_epa.notna()]
    return p.sort_values(["season","week","game_id"])

def qb_rating(history,player,season,week):
    h=history.loc[history.player_id.eq(player)&((history.season<season)|((history.season==season)&(history.week<week)))].tail(16)
    n=float(h.db.sum())
    # Empirical Bayes shrinkage: 150 league-average prior dropbacks.
    return float((h.passing_epa.sum()+150*.0)/(n+150)),n

def candidates(depth,roster,injuries,team,now):
    d=depth.loc[depth.team.eq(team)&depth.pos_abb.eq("QB")&depth.dt.le(now)].copy()
    if d.empty or now-d.dt.max()>pd.Timedelta(days=7): return []
    d=d.loc[d.dt.eq(d.dt.max())].sort_values("pos_rank")
    active=set(roster.loc[roster.team.eq(team),"gsis_id"])
    out=[]
    for _,r in d.drop_duplicates("gsis_id").iterrows():
        if r.gsis_id not in active: continue
        status=injuries.get((team,r.gsis_id),"UNKNOWN")
        if status in ("OUT","DOUBTFUL"): continue
        out.append({"id":str(r.gsis_id),"name":str(r.player_name),"status":status,"rank":int(r.pos_rank)})
    return out[:2]

def qb_features(frame,history):
    out=frame.copy()
    for side in ("home","away"):
        vals=[qb_rating(history,r[f"{side}_qb_id"],r.season,r.week) for _,r in out.iterrows()]
        out[f"{side}_qb_epa"]=[x[0] for x in vals]
        out[f"{side}_qb_db"]=[np.log1p(x[1]) for x in vals]
    return out

def model():
    return make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),Ridge(alpha=100))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--season",type=int,required=True)
    p.add_argument("--week",type=int)
    p.add_argument("--output-dir",default="outputs")
    a=p.parse_args()
    configure_cache(Path(".nfl_cache"))
    years=list(range(2018,a.season+1))
    raw,s=load_data(years);s=normalize_schedule(s)
    week=infer_target_week(s,a.season,a.week)
    tg=build_team_game_stats(raw,s)
    hist,cols=build_historical_dataset(s,add_pregame_rolling(tg))
    hist=before_week(hist,a.season,week)
    live=build_upcoming_features(s,latest_team_state(before_week(tg,a.season,week)),a.season,week,cols)
    players=normalize_teams(player_stats(years).to_pandas())
    completed=s.loc[s.home_score.notna()&s.away_score.notna(),"game_id"]
    history=qb_history(players.loc[players.game_id.isin(completed)])
    hist=hist.dropna(subset=["home_qb_id","away_qb_id"])
    hist=qb_features(hist,history)
    extra=["home_qb_epa","away_qb_epa","home_qb_db","away_qb_db"]
    # Evaluate the conditional starter model separately from the identical ridge baseline.
    scores={}
    for year in sorted(hist.season.unique()):
        train=hist.loc[hist.season<year];test=hist.loc[hist.season==year]
        if len(train)<500 or test.empty: continue
        scores[str(year)]={}
        for target in ("target_margin","target_total"):
            base=model().fit(train[cols],train[target])
            qb=model().fit(train[cols+extra],train[target])
            scores[str(year)][target]={"games":len(test),"baseline_mae":float(np.mean(abs(test[target]-base.predict(test[cols])))),
                "qb_conditional_mae":float(np.mean(abs(test[target]-qb.predict(test[cols+extra]))))}
    fits={t:model().fit(hist[cols+extra],hist[t]) for t in ("target_margin","target_total")}
    now=pd.Timestamp.now(tz="UTC")
    source_error=None
    try:
        depth=normalize_teams(nfl.load_depth_charts([a.season]).to_pandas())
        depth["dt"]=pd.to_datetime(depth.dt,errors="coerce",utc=True,format="mixed")
        roster=normalize_teams(nfl.load_rosters_weekly([a.season]).to_pandas())
        roster=roster.loc[roster.week.eq(week)&roster.status.eq("ACT")]
        from player_props import load_current_injuries
        inj=load_current_injuries(a.season,week)
        statuses={}
        if not inj.empty:
            for _,r in inj.iterrows():
                status=str(r.get("report_status","")).upper()
                if status in ("OUT","DOUBTFUL","QUESTIONABLE","PROBABLE"): statuses[(r.team,r.player_id)]=status
    except Exception as e:
        source_error=str(e);depth=pd.DataFrame();roster=pd.DataFrame();statuses={}
    output=[]
    for _,row in live.iterrows():
        opts={}
        for side in ("home","away"):
            opts[side]=candidates(depth,roster,statuses,row[f"{side}_team"],now) if not depth.empty else []
        scenarios=[]
        for home in opts["home"]:
            for away in opts["away"]:
                x=row.to_frame().T.copy()
                for side,q in (("home",home),("away",away)):
                    e,n=qb_rating(history,q["id"],a.season,week)
                    x[f"{side}_qb_epa"]=e;x[f"{side}_qb_db"]=np.log1p(n)
                margin=float(fits["target_margin"].predict(x[cols+extra])[0])
                total=float(fits["target_total"].predict(x[cols+extra])[0])
                scenarios.append({"home_qb":home["name"],"away_qb":away["name"],
                    "home_score":round((total+margin)/2,1),"away_score":round((total-margin)/2,1),
                    "margin":round(margin,2),"total":round(total,2)})
        output.append({"game_id":row.game_id,"home":opts["home"],"away":opts["away"],"scenarios":scenarios})
    out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True)
    report={"generated_at":now.isoformat(),"season":a.season,"week":week,"source_error":source_error,
            "method":"Depth chart and active weekly roster; injury status UNKNOWN unless explicitly reported. Historical actual starters are conditional, not verified pregame announcements.",
            "validation":scores,"games":output,"production_betting_enabled":False}
    (out/"qb_matchups.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("QB scenarios:",sum(len(g["scenarios"]) for g in output),flush=True)
if __name__=="__main__": main()
