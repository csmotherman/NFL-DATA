"""Audit year-to-year FTN box-count comparability, without assuming causality."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import pandas as pd
import numpy as np
import nflreadpy as nfl
from play_matchup_research import COLS,prepare
from tactical_matchup_research import join_ftn
from nfl_edge import configure_cache,normalize_schedule
from schedule_loader import load_nflverse_schedules

STRATA=["down_group","distance_group","score_group","shotgun_state"]
def standardize(p,base_year=2023,min_n=30):
    g=p.groupby(["season"]+STRATA,observed=True).heavy.agg(["sum","count"]).reset_index()
    base=g.loc[g.season.eq(base_year)&g["count"].ge(min_n),STRATA+["count"]].rename(columns={"count":"base_n"})
    rows=[]
    for year,z in g.groupby("season"):
        x=base.merge(z.loc[z["count"].ge(min_n)],on=STRATA,how="inner",validate="one_to_one")
        n=x.base_n.sum()
        rows.append({"season":int(year),"matched_strata":len(x),"baseline_strata":len(base),
                     "base_weight_coverage":float(n/base.base_n.sum()) if len(base) else None,
                     "standardized_heavy_rate":float(np.average(x["sum"]/x["count"],weights=x.base_n)) if n else None})
    return rows

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--end",type=int,required=True);ap.add_argument("--output-dir",default="reports/charting_drift");a=ap.parse_args()
    configure_cache(Path(".nfl_cache"));out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True);frames=[];reports=[]
    for y in range(2022,a.end+1):
        s=normalize_schedule(load_nflverse_schedules([y]).to_pandas())
        s=s.loc[s.game_type.eq("REG")&s.home_score.notna()&s.away_score.notna()]
        raw=nfl.load_pbp([y]).select(list(dict.fromkeys(COLS+["shotgun"]))).to_pandas()
        p=prepare(join_ftn(raw,nfl.load_ftn_charting([y]).to_pandas()),s)
        p=p.loc[p.family.eq("designed_run")].copy()
        box=pd.to_numeric(p.n_defense_box,errors="coerce")
        valid=box.between(1,11)&box.mod(1).eq(0)
        p["heavy"]=box.ge(8).astype(float).where(valid)
        p["box"]=box.where(valid)
        p["shotgun_state"]=p.shotgun.map({0:"under_center_or_other",1:"shotgun"}).fillna("unknown")
        z=p.loc[valid].copy();frames.append(z)
        r={"season":y,"eligible":len(p),"charted_valid":len(z),"heavy_rate":float(z.heavy.mean()),"mean_box":float(z.box.mean()),
           "box_counts":{str(k):int(v) for k,v in p.box.astype("string").fillna("unknown").value_counts().items()},
           "by_shotgun":z.groupby("shotgun_state").heavy.agg(["size","mean"]).reset_index().to_dict("records")}
        reports.append(r);print("BOX_DRIFT",json.dumps(r),flush=True)
    p=pd.concat(frames,ignore_index=True)
    std=standardize(p)
    pd.DataFrame(std).to_csv(out/"standardized.csv",index=False)
    p.groupby(["season"]+STRATA+["box"],observed=True).size().rename("plays").reset_index().to_csv(out/"stratum_counts.csv",index=False)
    (out/"report.json").write_text(json.dumps({"seasons":reports,"standardized":std,"limitations":["2023 mix standardized within matched down, distance, score and shotgun strata with >=30 plays per era; coverage varies by year.","Shotgun=0 does not uniquely identify under-center formation.","No full personnel, formation or charting-vendor verification. Residual differences may reflect football changes, measurement changes or other confounding. No correction applied."]},indent=2)+"\n")
    print("BOX_STANDARDIZED",json.dumps(std),flush=True)
if __name__=="__main__":main()
