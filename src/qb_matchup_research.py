"""QB identity/availability research with explicitly distinct historical scenarios.

The current game's dominant passer is retrospective and NOT a pregame input.
The previous game's dominant QB is a naive pregame proxy, not a verified starter.
Compare both on the same rows to quantify potential value and selection risk.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import nflreadpy as nfl
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge
from play_matchup_research import COLS,prepare
from nfl_edge import configure_cache,normalize_schedule
from schedule_loader import load_nflverse_schedules

KEY=["game_id","season","week","gameday","team","opponent_team"]
METRICS=["epa","sack_outcome","scramble_outcome","target_depth"]
def assign_qb(p):
    a=p.passer_player_id.astype("string")
    r=p.rusher_player_id.astype("string")
    conflict=p.qb_scramble.eq(1)&a.notna()&r.notna()&a.ne(r).fillna(False)
    # Use rusher only on explicitly flagged scrambles; conflicts quarantined.
    q=a.fillna(r.where(p.qb_scramble.eq(1))).mask(conflict)
    return q,conflict

def aggregate(p,keys):
    g=p.groupby(keys,observed=True)
    n=g.size().rename("opportunities")
    vals=[]
    for m in METRICS:
        vals.append(g[m].agg(["sum","count"]).rename(columns={"sum":m+"_sum","count":m+"_n"}))
    return pd.concat([n]+vals,axis=1).reset_index()

def prior(g,season,week,date):
    return g.loc[g.gameday.lt(date)&g.season.ge(season-1)&((g.season<season)|(g.season.eq(season)&g.week.lt(week)))].sort_values(["gameday","game_id"])

def profile(g,prefix):
    a=g.tail(8);out={}
    for m in METRICS:
        n=a[m+"_n"].sum()
        out[prefix+m]=float(a[m+"_sum"].sum()/n) if n>=30 else np.nan
        out[prefix+m+"_n"]=int(n)
    return out

def panel(team,qb):
    q=qb.sort_values(["opportunities","qb_id"],ascending=[False,True]).drop_duplicates(["game_id","team"])
    dom=team.merge(q[["game_id","team","qb_id","opportunities"]].rename(columns={"opportunities":"qb_opps"}),on=["game_id","team"],how="left",validate="one_to_one")
    dom["qb_id"]=dom.qb_id.where(dom.qb_opps.ge(.6*dom.opportunities))
    ts={k:g for k,g in dom.groupby("team")}
    ds={k:g for k,g in dom.groupby("opponent_team")}
    qs={k:g for k,g in qb.groupby("qb_id")}
    rows=[]
    for x in dom.itertuples(index=False):
        h=prior(ts[x.team],x.season,x.week,x.gameday)
        d=prior(ds[x.opponent_team],x.season,x.week,x.gameday)
        prev=h.iloc[-1].qb_id if len(h) else None
        known=pd.notna(x.qb_id) and pd.notna(prev)
        row={k:getattr(x,k) for k in KEY}
        row.update(actual_qb=x.qb_id,proxy_qb=prev,changed=bool(known and prev!=x.qb_id),identity_known=bool(known))
        row.update(profile(h,"off_"));row.update(profile(d,"def_"))
        empty=qb.iloc[:0]
        for who,prefix in ((x.qb_id,"actual_"),(prev,"proxy_")):
            z=qs.get(who,empty) if pd.notna(who) else empty
            row.update(profile(prior(z,x.season,x.week,x.gameday),prefix))
        for m in METRICS:
            n=getattr(x,m+"_n")
            row["target_"+m]=getattr(x,m+"_sum")/n if n else np.nan
        rows.append(row)
    return pd.DataFrame(rows)

def evaluate(x):
    # Same complete-identity observations across all three variants; missing
    # QB history remains missing and is imputed on training data only.
    x=x.loc[x.identity_known].copy();out=[]
    core=[p+m for p in ("off_","def_") for m in METRICS]
    for year in range(2023,int(x.season.max())+1):
        for m in METRICS:
            target="target_"+m
            train=x.loc[x.season.between(2021,year-1)&x[target].notna()]
            test=x.loc[x.season.eq(year)&x[target].notna()]
            for variant,cols in {"team":core,"previous_qb_proxy":core+["proxy_"+v for v in METRICS],"actual_qb_conditional":core+["actual_"+v for v in METRICS]}.items():
                cols=[c for c in cols if train[c].notna().sum()>=30]
                fit=make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),Ridge(alpha=100.)).fit(train[cols],train[target])
                pred=fit.predict(test[cols])
                for group,mask in [("all",np.ones(len(test),bool)),("changed",test.changed.to_numpy()),("unchanged",~test.changed.to_numpy())]:
                    if not mask.any():continue
                    d=pred[mask]-test[target].to_numpy()[mask]
                    out.append({"season":year,"target":m,"group":group,"variant":variant,"n":int(mask.sum()),"mae":float(np.abs(d).mean()),"mse":float(np.square(d).mean())})
    return out

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--end",type=int,required=True);ap.add_argument("--output-dir",default="reports/qb_matchup_research");a=ap.parse_args()
    configure_cache(Path(".nfl_cache"));out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True);teams=[];qbs=[];reports=[]
    for year in range(2020,a.end+1):
        s=normalize_schedule(load_nflverse_schedules([year]).to_pandas());s=s.loc[s.game_type.eq("REG")&s.home_score.notna()&s.away_score.notna()]
        raw=nfl.load_pbp([year]).select(list(dict.fromkeys(COLS+["passer_player_id","rusher_player_id"]))).to_pandas()
        p=prepare(raw,s);p=p.loc[p.family.eq("dropback")].copy()
        p["qb_id"],conflict=assign_qb(p)
        p["scramble_outcome"]=p.qb_scramble.astype(float)
        p["target_depth"]=pd.to_numeric(p.air_yards,errors="coerce").where(p.target_observed)
        r={"season":year,"dropbacks":len(p),"passer_id_known":int(p.passer_player_id.notna().sum()),"assigned_qb":int(p.qb_id.notna().sum()),"conflicts":int(conflict.sum()),
           "sack_id_known":int((p.sack.eq(1)&p.qb_id.notna()).sum()),"sacks":int(p.sack.eq(1).sum()),"scramble_id_known":int((p.qb_scramble.eq(1)&p.qb_id.notna()).sum()),"scrambles":int(p.qb_scramble.eq(1).sum())}
        print("QB_ID_AUDIT",json.dumps(r),flush=True);reports.append(r)
        teams.append(aggregate(p,KEY));qbs.append(aggregate(p.loc[p.qb_id.notna()],KEY+["qb_id"]))
    team=pd.concat(teams,ignore_index=True);qb=pd.concat(qbs,ignore_index=True)
    x=panel(team,qb);x.to_parquet(out/"qb_scenario_panel.parquet",index=False)
    rows=evaluate(x);pd.DataFrame(rows).to_csv(out/"comparisons.csv",index=False)
    print("QB_SCENARIO_RESULTS",json.dumps([r for r in rows if r["season"]>=2025]),flush=True)
    (out/"report.json").write_text(json.dumps({"coverage":reports,"results":rows,"limitations":["Actual dominant QB >=60% of qualifying team dropbacks is retrospective and is not known at kickoff.","Previous-game dominant QB is a naive proxy; injuries/depth chart announcements not verified.","Both variants restricted to rows with actual and previous identity; conditional actual QB advantage is not live performance.","Player profile contains historical team/system effects; no causal individual ability isolation.","Fixed shrinkage/regularization; annual holdouts; no production promotion."]},indent=2)+"\n")
if __name__=="__main__":main()
