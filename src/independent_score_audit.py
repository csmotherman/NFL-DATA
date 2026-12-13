"""Independent ESPN scoreboard reconciliation for completed NFL games.

Never fills missing provider results or rewrites source records. A mismatch
blocks certification; absent upstream data is reported separately.
"""
from __future__ import annotations
import argparse
import json
from datetime import datetime,timezone
from pathlib import Path
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from data_contract import normalize_teams

BASE="https://site.api.espn.com/apis/site/v2/sports/football/nfl"
ESPN_ALIASES={"WSH":"WAS","LAR":"LA","STL":"LA","SD":"LAC","OAK":"LV","JAC":"JAX"}

def normalize_espn_team(value):
    return ESPN_ALIASES.get(str(value),str(value))

def session():
    s=requests.Session()
    s.mount("https://",HTTPAdapter(max_retries=Retry(total=3,backoff_factor=.5,status_forcelist=[429,500,502,503,504],allowed_methods=["GET"])))
    return s

def scoreboard_rows(payload):
    rows=[]
    for event in payload.get("events",[]):
        for game in event.get("competitions",[]):
            if not game.get("status",{}).get("type",{}).get("completed",False):
                continue
            sides={c.get("homeAway"):c for c in game.get("competitors",[])}
            if not {"home","away"}.issubset(sides): continue
            rows.append({"espn_id":str(event["id"]),"home_team":normalize_espn_team(sides["home"]["team"]["abbreviation"]),
                         "away_team":normalize_espn_team(sides["away"]["team"]["abbreviation"]),
                         "home_score":int(sides["home"]["score"]),"away_score":int(sides["away"]["score"])})
    return pd.DataFrame(rows,columns=["espn_id","home_team","away_team","home_score","away_score"])

def compare(schedules,espn):
    final=normalize_teams(schedules.loc[schedules.home_score.notna()&schedules.away_score.notna()])
    cols=["home_team","away_team","home_score","away_score"]
    final=final.copy()
    final["espn_id"]=final.espn.astype("string").str.replace(r"\\.0$","",regex=True)
    if final.espn_id.isna().any() or final.espn_id.duplicated().any():
        raise ValueError("Missing or duplicate ESPN identifiers in final schedules")
    espn=espn.drop_duplicates()
    if espn.espn_id.duplicated().any(): raise ValueError("Ambiguous ESPN event ID")
    join=final[["game_id","week","espn_id"]+cols].merge(espn,on="espn_id",how="left",suffixes=("_nflverse","_espn"),indicator=True,validate="one_to_one")
    match=join["_merge"].eq("both")
    for c in cols:
        match &= join[f"{c}_nflverse"].eq(join[f"{c}_espn"])
    missing=join["_merge"].eq("left_only")
    mismatch=~match&~missing
    return {"completed":len(join),"matched":int(match.sum()),"missing":int(missing.sum()),"mismatched":int(mismatch.sum())},join.loc[~match].drop(columns="_merge")

def main():
    from schedule_loader import load_nflverse_schedules
    from nfl_edge import normalize_schedule
    p=argparse.ArgumentParser()
    p.add_argument("--season",type=int,required=True)
    p.add_argument("--output-dir",default="outputs/shadow_v2/independent")
    args=p.parse_args()
    schedule=normalize_schedule(load_nflverse_schedules([args.season]).to_pandas())
    schedule=schedule.loc[schedule.game_type.eq("REG")]
    completed=schedule.loc[schedule.home_score.notna()&schedule.away_score.notna()]
    out=Path(args.output_dir);out.mkdir(parents=True,exist_ok=True)
    frames=[]
    with session() as s:
        for week in sorted(completed.week.unique()):
            response=s.get(BASE+"/scoreboard",params={"dates":args.season,"seasontype":2,"week":int(week),"limit":100},timeout=25)
            response.raise_for_status()
            frames.append(scoreboard_rows(response.json()))
    espn=pd.concat(frames,ignore_index=True) if frames else scoreboard_rows({})
    report,errors=compare(schedule,espn)
    errors.to_csv(out/"score_discrepancies.csv",index=False)
    report.update(season=args.season,generated_at=datetime.now(timezone.utc).isoformat(),scope="final scores and team identities only; not individual box-score stats")
    (out/"score_audit.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report,flush=True)
    if report["missing"] or report["mismatched"]:
        raise ValueError("Independent scoreboard audit did not reconcile every completed game")

if __name__=="__main__":
    main()
