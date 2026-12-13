"""Compact team-game scrimmage play features from nflverse PBP.
Raw play files are cached outside public outputs; only aggregates are published.
Scrambles are dropbacks; kneels, spikes and no-plays are excluded.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from data_contract import normalize_teams

REQUIRED=["game_id","play_id","season","week","season_type","posteam","defteam",
          "play_type","epa","yards_gained","qb_scramble","down","yardline_100","wp"]

def aggregate_pbp(raw):
    missing=set(REQUIRED)-set(raw)
    if missing:
        raise ValueError(f"Missing PBP columns: {sorted(missing)}")
    p=raw[REQUIRED].copy()
    p=p.loc[p.season_type.eq("REG")&p.play_type.isin(["pass","run"])&p.posteam.notna()&p.defteam.notna()]
    if p.duplicated(["game_id","play_id"]).any():
        raise ValueError("Duplicate scrimmage play IDs")
    for c in ("epa","yards_gained","qb_scramble","down","yardline_100","wp"):
        p[c]=pd.to_numeric(p[c],errors="coerce")
    p=p.rename(columns={"posteam":"team","defteam":"opponent_team"})
    p=normalize_teams(p)
    p["dropback"]=p.play_type.eq("pass")|p.qb_scramble.eq(1)
    p["designed_run"]=~p.dropback
    p["valid"]=p.epa.notna()&np.isfinite(p.epa)
    p["competitive"]=p.wp.between(.05,.95)
    p["early"]=p.down.isin([1,2])
    p["redzone"]=p.yardline_100.le(20)
    p["success"]=p.epa.gt(0)&p.valid
    p["explosive"]=np.where(p.dropback,p.yards_gained.ge(20),p.yards_gained.ge(10))
    keys=["game_id","season","week","team","opponent_team"]
    base=p.groupby(keys,observed=True).size().rename("scrimmage_plays").to_frame()
    def component(name,mask):
        v=p.loc[mask&p.valid]
        grouped=v.groupby(keys,observed=True).agg(
            epa_sum=("epa","sum"),plays=("epa","size"),successes=("success","sum"),
            explosives=("explosive","sum"),yardage=("yards_gained","sum"))
        grouped=grouped.add_prefix(name+"_")
        return grouped
    for name,mask in (("all",pd.Series(True,index=p.index)),("dropback",p.dropback),
                      ("designed_run",p.designed_run),("competitive",p.competitive),
                      ("early_down",p.early),("redzone",p.redzone)):
        base=base.join(component(name,mask),how="left")
        for c in ("epa_sum","plays","successes","explosives","yardage"):
            base[f"{name}_{c}"]=base[f"{name}_{c}"].fillna(0)
        n=base[f"{name}_plays"].replace(0,np.nan)
        base[f"{name}_epa_per_play"]=base[f"{name}_epa_sum"]/n
        base[f"{name}_success_rate"]=base[f"{name}_successes"]/n
        base[f"{name}_explosive_rate"]=base[f"{name}_explosives"]/n
    base["epa_coverage"]=base.all_plays/base.scrimmage_plays
    return base.reset_index()

def validate_coverage(features,schedule):
    final=schedule.loc[schedule.home_score.notna()&schedule.away_score.notna()]
    expected=pd.concat([final[["game_id","home_team"]].rename(columns={"home_team":"team"}),
                        final[["game_id","away_team"]].rename(columns={"away_team":"team"})])
    actual=features.loc[features.game_id.isin(final.game_id)]
    check=expected.merge(actual[["game_id","team"]],on=["game_id","team"],how="outer",indicator=True,validate="one_to_one")
    if not check["_merge"].eq("both").all():
        raise ValueError(f"PBP team-game coverage mismatch: {check['_merge'].value_counts().to_dict()}")
    if actual.epa_coverage.lt(.95).any():
        raise ValueError("Less than 95% EPA coverage in a completed team-game")
    return actual

def main():
    import nflreadpy as nfl
    from nfl_edge import normalize_schedule,configure_cache
    from schedule_loader import load_nflverse_schedules
    p=argparse.ArgumentParser()
    p.add_argument("--season",type=int,required=True)
    p.add_argument("--start-season",type=int)
    p.add_argument("--output-dir",default="outputs/pbp")
    p.add_argument("--rebuild-history",action="store_true")
    args=p.parse_args()
    configure_cache(Path(".nfl_cache"))
    out=Path(args.output_dir);out.mkdir(parents=True,exist_ok=True)
    reports=[]
    for season in range(args.start_season or args.season,args.season+1):
        path=out/f"team_game_{season}.parquet"
        if season<args.season and path.exists() and not args.rebuild_history:
            continue
        raw=nfl.load_pbp([season]).select(REQUIRED).to_pandas()
        features=aggregate_pbp(raw)
        s=normalize_schedule(load_nflverse_schedules([season]).to_pandas())
        s=s.loc[s.game_type.eq("REG")]
        features=validate_coverage(features,s)
        features.to_parquet(path,index=False)
        reports.append({"season":season,"rows":len(features),"games":features.game_id.nunique(),
                        "min_epa_coverage":float(features.epa_coverage.min()),
                        "sha256":hashlib.sha256(path.read_bytes()).hexdigest()})
    (out/"pbp_report.json").write_text(json.dumps({"generated_at":datetime.now(timezone.utc).isoformat(),
        "definition":"Scrimmage EPA excluding kneels/spikes/no-plays; scrambles are dropbacks",
        "new_partitions":reports},indent=2)+"\n")

if __name__=="__main__":
    main()
