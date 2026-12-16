"""Validate strength-of-opponent adjustment against matched raw baselines.

Uses verified historical fact tables and weekly snapshots from the same run.
Forecast a future team-game metric rate, conditional on the metric's realized
opportunities. Actual denominator weights evaluation, never the forecast.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from football_adjusted_context import SPECS
from nfl_edge import configure_cache,normalize_schedule
from schedule_loader import load_nflverse_schedules

def raw_profile(prior,side,league):
    x=prior.loc[prior.denominator.gt(0)&prior.numerator.notna()].copy()
    x["weighted_num"]=x.numerator*x.recency
    x["weighted_den"]=x.denominator*x.recency
    g=x.groupby(side)[["weighted_num","weighted_den","denominator"]].sum()
    g["raw"]=g.weighted_num/g.weighted_den
    g["shrunk"]=(g.weighted_num+100*league)/(g.weighted_den+100)
    return g

def evaluate(facts,schedule,snapshots):
    s=schedule[["game_id","gameday"]].copy();s["gameday"]=pd.to_datetime(s.gameday)
    f=facts.merge(s,on="game_id",validate="many_to_one")
    r=snapshots.copy();r["cutoff"]=pd.to_datetime(r.cutoff)
    rows=[];coverage=[]
    for metric,split in SPECS:
        a=f.loc[f.metric.eq(metric)&f.split.eq(split)&f.denominator.gt(0)&f.numerator.notna()].copy()
        b=r.loc[r.metric.eq(metric)&r.split.eq(split)]
        if a.empty or b.empty:
            coverage.append({"metric":metric,"split":split,"status":"unavailable","facts":len(a),"snapshots":len(b)})
            continue
        coverage.append({"metric":metric,"split":split,"status":"available","facts":len(a),"snapshots":len(b)})
        for (year,week),test in a.loc[a.season.ge(2023)].groupby(["season","week"]):
            snap=b.loc[b.season.eq(year)&b.week.eq(week)]
            if snap.empty:continue
            if snap.cutoff.nunique()!=1 or snap.league_mean.nunique()!=1:raise ValueError("Inconsistent snapshot")
            cutoff=snap.cutoff.iloc[0];league=float(snap.league_mean.iloc[0])
            prior=a.loc[a.gameday.lt(cutoff)&a.season.ge(year-1)&((a.season<year)|(a.season.eq(year)&a.week.lt(week)))].copy()
            if (test.gameday.lt(cutoff)).any():raise ValueError("Lookahead")
            prior["recency"]=np.where(prior.season.eq(year),1.,.2)
            x=test.copy()
            for side,col,prefix in [("offense","team","off_"),("defense","opponent_team","def_")]:
                raw=raw_profile(prior,col,league).reset_index()
                raw=raw.rename(columns={k:prefix+k for k in ("raw","shrunk","denominator")})
                x=x.merge(raw,on=col,how="left",validate="many_to_one")
                adj=snap.loc[snap.side.eq(side),["team","adjusted_rate","observed_n"]].rename(columns={"team":col,"adjusted_rate":prefix+"adj","observed_n":prefix+"n"})
                x=x.merge(adj,on=col,how="left",validate="many_to_one")
            x=x.loc[x.off_adj.notna()&x.def_adj.notna()&x.off_denominator.ge(30)&x.def_denominator.ge(30)].copy()
            if x.empty:continue
            for p in ("off_","def_"):
                if not np.allclose(x[p+"denominator"],x[p+"n"]):raise ValueError("Raw and adjusted evidence differ")
            y=x.numerator/x.denominator
            preds={"league":np.full(len(x),league),"offense_raw":x.off_raw,
                "raw_additive":x.off_raw+x.def_raw-league,
                "raw_shrunk_additive":x.off_shrunk+x.def_shrunk-league,
                "adjusted_additive":x.off_adj+x.def_adj-league}
            for name,p in preds.items():
                p=np.asarray(p)
                if metric in ("success_rate","sack_rate"):p=np.clip(p,0,1)
                z=x[["game_id","season","week","team","metric","split","denominator"]].copy()
                z["variant"]=name;z["actual"]=y;z["pred"]=p;z["sq"]=(p-y)**2;z["abs"]=(p-y).abs()
                rows.append(z)
    if not rows:raise ValueError("No matched evaluations")
    return pd.concat(rows,ignore_index=True),coverage

def summarize(x):
    rng=np.random.default_rng(42);rows=[]
    for (year,metric,split),g in x.groupby(["season","metric","split"]):
        b=g.loc[g.variant.eq("raw_shrunk_additive")].copy();b["weighted"]=b.sq*b.denominator
        b=b.groupby("game_id")[["weighted","denominator"]].sum()
        for name,v in g.groupby("variant"):
            a=v.assign(weighted=v.sq*v.denominator).groupby("game_id")[["weighted","denominator"]].sum().join(b,rsuffix="_base",how="inner")
            if len(a)!=len(b) or not a.denominator.eq(a.denominator_base).all():raise ValueError("Unmatched games")
            n=a.denominator.to_numpy();d=(a.weighted-a.weighted_base).to_numpy()
            ix=rng.integers(0,len(a),size=(500,len(a)));boot=d[ix].sum(axis=1)/n[ix].sum(axis=1)
            rows.append({"season":int(year),"metric":metric,"split":split,"variant":name,"team_games":len(v),
                "opportunities":int(v.denominator.sum()),"weighted_mse":float(np.average(v.sq,weights=v.denominator)),
                "team_game_mae":float(v["abs"].mean()),"delta_vs_shrunk_raw":float(d.sum()/n.sum()),
                "game_bootstrap_95":[float(t) for t in np.quantile(boot,[.025,.975])]})
    return rows

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--start",type=int,default=2014);ap.add_argument("--end",type=int,required=True)
    ap.add_argument("--facts-dir",default="reports/football_facts");ap.add_argument("--snapshots",default="reports/football_adjusted/adjusted_snapshots.parquet");ap.add_argument("--output-dir",default="reports/adjusted_validation");a=ap.parse_args()
    configure_cache(Path(".nfl_cache"));out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True)
    years=list(range(a.start,a.end+1));f=[]
    for y in years:
        p=pd.read_parquet(Path(a.facts_dir)/f"facts_{y}.parquet")
        if not p.version.eq("1.2.0").all():raise ValueError("Unexpected fact version")
        f.append(p.loc[p.role.eq("team")&(p.metric+"__"+p.split).isin([m+"__"+s for m,s in SPECS])])
    s=normalize_schedule(load_nflverse_schedules(years).to_pandas())
    x,c=evaluate(pd.concat(f,ignore_index=True),s,pd.read_parquet(a.snapshots));r=summarize(x)
    x.to_parquet(out/"paired_predictions.parquet",index=False);pd.DataFrame(r).to_csv(out/"comparisons.csv",index=False)
    (out/"report.json").write_text(json.dumps({"source_run":49075691986,"coverage":c,"results":r,"limitations":["Actual future metric opportunities define matched evaluation and weights, not forecast inputs; not a full pregame volume forecast.","Same recency weights and minimum observed counts for all variants; raw shrinkage prior 100 fixed exploratory choice.","Adjusted effects are descriptive team/opponent associations, not causal ability. No player availability or independent untouched confirmation.","Sparse split samples and changing charting definitions may limit comparability. Game bootstrap excludes serial dependence/model-selection effects. No production promotion."]},indent=2)+"\n")
    print("ADJUSTED_SPEC_COVERAGE",json.dumps(c),flush=True)
    print("ADJUSTED_VALIDATION",json.dumps([z for z in r if z["season"]>=2025 and z["variant"] in ("raw_shrunk_additive","adjusted_additive")]),flush=True)
if __name__=="__main__":main()
