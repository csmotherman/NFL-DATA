"""Test context-preserving team effects on held-out drive outcomes.

Research only. Use actual drive-start states, never terminal drive metadata.
Team residuals compare observed results with the context model's expected
outcome counts, rather than replacing score/time-conditioned probabilities
with field-position-only team frequencies.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from drive_outcome_research import OUTCOMES,fit_probs
from nfl_edge import normalize_schedule,configure_cache
from schedule_loader import load_nflverse_schedules

def residual_probabilities(train,test,strength=100.,recent_games=8):
    base=fit_probs(train,test,"context")
    expected=fit_probs(train,train,"context")
    y=pd.Categorical(train.fixed_drive_result,categories=OUTCOMES).codes
    actual=np.eye(len(OUTCOMES))[y]
    factors=[]
    for side in ("team","opponent_team"):
        by={}
        # Recent completed games for each unit, not a fixed count of drives.
        for team,g in train.reset_index(drop=True).groupby(side,sort=False):
            ids=g[["game_id","gameday"]].drop_duplicates().sort_values(["gameday","game_id"]).tail(recent_games).game_id
            idx=g.index[g.game_id.isin(ids)].to_numpy()
            observed=actual[idx].sum(axis=0);exp=expected[idx].sum(axis=0)
            # A league-distributed prior with positive mass for rare events.
            prior=(expected.mean(axis=0)*strength)+1
            by[team]=np.log((observed+prior)/(exp+prior))
        factors.append(np.vstack([by.get(t,np.zeros(len(OUTCOMES))) for t in test[side]]))
    # Fixed conservative half-strength for each effect; no holdout tuning.
    p=base*np.exp(.5*factors[0]+.5*factors[1])
    p=p/p.sum(axis=1,keepdims=True)
    if not np.isfinite(p).all() or (p<=0).any():raise ValueError("Invalid probability")
    return p

def prior_history(x,season,week,cutoff):
    return x.loc[x.gameday.lt(cutoff)&x.season.ge(season-3)&((x.season<season)|(x.season.eq(season)&x.week.lt(week)))].copy()

def evaluate(x):
    x=x.loc[x.research_eligible].copy()
    if x.gameday.isna().any():raise ValueError("Missing dates")
    rows=[];cal=[]
    for (season,week),test in x.loc[x.season.ge(2023)].groupby(["season","week"]):
        train=prior_history(x,season,week,test.gameday.min())
        if len(train)<1000:continue
        y=pd.Categorical(test.fixed_drive_result,categories=OUTCOMES).codes
        actual=np.eye(len(OUTCOMES))[y]
        predictions={"league":fit_probs(train,test,"league"),"context":fit_probs(train,test,"context"),
                    "field_only_team":fit_probs(train,test,"context_team_opponent"),
                    "context_residual_team":residual_probabilities(train,test)}
        for name,p in predictions.items():
            r=test[["game_id","season","week"]].copy()
            r["variant"]=name;r["log_loss"]=-np.log(p[np.arange(len(test)),y])
            r["brier"]=np.square(p-actual).sum(axis=1)
            rows.append(r)
            for k,outcome in enumerate(OUTCOMES):
                z=pd.DataFrame({"season":season,"variant":name,"outcome":outcome,"probability":p[:,k],"actual":actual[:,k]})
                z["bin"]=np.minimum(9,(z.probability*10).astype(int))
                cal.append(z.groupby(["season","variant","outcome","bin"]).agg(n=("actual","size"),predicted_sum=("probability","sum"),actual_sum=("actual","sum")).reset_index())
    return pd.concat(rows,ignore_index=True),pd.concat(cal,ignore_index=True)

def summarize(losses):
    rng=np.random.default_rng(42);out=[]
    for year,g in losses.groupby("season"):
        base=g.loc[g.variant.eq("context")].groupby("game_id").log_loss.agg(["sum","count"])
        for variant,v in g.groupby("variant"):
            cluster=v.groupby("game_id").log_loss.agg(["sum","count"]).join(base,rsuffix="_base",how="inner")
            if len(cluster)!=len(base) or not cluster["count"].eq(cluster.count_base).all():raise ValueError("Unmatched comparison")
            delta=(cluster["sum"]-cluster.sum_base).to_numpy();n=cluster["count"].to_numpy()
            ix=rng.integers(0,len(n),size=(1000,len(n)))
            diff=delta[ix].sum(axis=1)/n[ix].sum(axis=1)
            out.append({"season":int(year),"variant":variant,"drives":len(v),"games":len(cluster),"log_loss":float(v.log_loss.mean()),"brier":float(v.brier.mean()),
                        "delta_vs_context":float(delta.sum()/n.sum()),"game_bootstrap_95":[float(z) for z in np.quantile(diff,[.025,.975])]})
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument("--end",type=int,required=True);p.add_argument("--states-dir",default="reports/drive_outcome_research");p.add_argument("--output-dir",default="reports/drive_residual_research")
    a=p.parse_args();configure_cache(Path(".nfl_cache"));out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True)
    years=list(range(2020,a.end+1))
    x=pd.concat([pd.read_parquet(Path(a.states_dir)/f"drive_states_{y}.parquet") for y in years],ignore_index=True)
    s=normalize_schedule(load_nflverse_schedules(years).to_pandas())
    s["gameday"]=pd.to_datetime(s.gameday)
    x=x.merge(s[["game_id","gameday"]],on="game_id",validate="many_to_one")
    losses,cal=evaluate(x);r=summarize(losses)
    losses.to_parquet(out/"paired_losses.parquet",index=False)
    cal=cal.groupby(["season","variant","outcome","bin"])[["n","predicted_sum","actual_sum"]].sum().reset_index()
    cal["predicted"]=cal.predicted_sum/cal.n;cal["observed"]=cal.actual_sum/cal.n
    cal.to_csv(out/"calibration.csv",index=False)
    (out/"report.json").write_text(json.dumps({"results":r,"status":"research_only","limitations":["Actual drive-start conditions are conditional inputs, not pregame knowledge.","Earlier-week history assumes corrected data available before cutoff; no historical publication archive.","Recent team residuals estimated relative to fitted in-sample context; not opponent-strength or personnel adjustments.","Game bootstrap accounts for within-game clustering but not serial dependence across games or model selection.","Fixed shrinkage and half-strength effects are diagnostic choices, not optimized."]},indent=2)+"\n")
    print("RESIDUAL_DRIVE_RESULTS",json.dumps(r),flush=True)
if __name__=="__main__":main()
