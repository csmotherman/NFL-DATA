"""Week-scoped QB portrait identities, sourced from nflverse player IDs.
Portraits are informational depth-chart candidates, never confirmed starters.
"""
import argparse,json,re
from pathlib import Path
from datetime import datetime,timezone
from urllib.parse import urlparse
import pandas as pd
import nflreadpy as nfl
from data_contract import normalize_teams

def portrait(row):
    for col in ("headshot_url","headshot"):
        val=row.get(col)
        if isinstance(val,str) and val.startswith("https://") and urlparse(val).hostname in {"a.espncdn.com","cdn.espn.com","static.www.nfl.com","static.nfl.com","www.nfl.com","resources.nfl.com"}:return val
    for col in ("espn_id","espn"):
        val=row.get(col)
        if pd.notna(val) and re.fullmatch(r"\d+(?:\.0)?",str(val)):
            return "https://a.espncdn.com/i/headshots/nfl/players/full/"+str(val).split(".")[0]+".png"
    return None

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--season",type=int,required=True);ap.add_argument("--week",type=int,required=True);ap.add_argument("--output-dir",default="outputs");a=ap.parse_args()
    now=pd.Timestamp.now(tz="UTC")
    players=nfl.load_players().to_pandas()
    idcol=next(k for k in ("gsis_id","player_id") if k in players)
    players=players.loc[players[idcol].notna()].drop_duplicates(idcol).set_index(idcol)
    depth=normalize_teams(nfl.load_depth_charts([a.season]).to_pandas())
    depth["dt"]=pd.to_datetime(depth.dt,utc=True,errors="coerce",format="mixed")
    depth=depth.loc[depth.pos_abb.eq("QB")&depth.dt.le(now)&depth.dt.ge(now-pd.Timedelta(days=7))&depth.gsis_id.notna()]
    roster=normalize_teams(nfl.load_rosters_weekly([a.season]).to_pandas())
    roster=roster.loc[roster.week.eq(a.week)&roster.status.eq("ACT")&roster.gsis_id.notna()]
    data={}
    for team,g in depth.groupby("team"):
        g=g.loc[g.dt.eq(g.dt.max())].sort_values("pos_rank")
        active=set(roster.loc[roster.team.eq(team),"gsis_id"])
        options=[]
        for _,q in g.drop_duplicates("gsis_id").iterrows():
            pid=q.gsis_id
            if pid not in active:continue
            p=players.loc[pid].to_dict() if pid in players.index else {}
            rr=roster.loc[roster.team.eq(team)&roster.gsis_id.eq(pid)].iloc[0].to_dict()
            url=portrait(p) or portrait(rr)
            options.append(dict(id=str(pid),name=str(q.player_name),headshot_url=url,rank=int(q.pos_rank),status="Depth-chart candidate; starter unconfirmed"))
            if len(options)==2:break
        if options:data[str(team)]=options
    result=dict(schema_version=1,season=a.season,week=a.week,generated_at_utc=now.isoformat(),source="nflverse weekly roster, depth chart and player ID crosswalk",teams=data)
    out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True)
    (out/"qb_portraits.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print("QB_PORTRAITS",json.dumps(result),flush=True)
    print("QB_PORTRAIT_COVERAGE",len(data),sum(bool(v[0]["headshot_url"]) for v in data.values()),flush=True)
if __name__=="__main__":main()
