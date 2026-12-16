"""Weekly opponent-adjusted descriptive ratings with explicit evidence.
Fit offense and opponent-defense effects jointly on earlier completed games.
No production forecasts or simulator.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from nfl_edge import normalize_schedule,configure_cache
from schedule_loader import load_nflverse_schedules

SPECS=[("epa_per_play","all"),("dropback_epa","all"),("designed_rush_epa","all"),
       ("success_rate","all"),("sack_rate","all"),("epa_per_play","neutral"),
       ("dropback_epa","third_long"),("target_epa","deep_20plus"),
       ("dropback_epa","blitz"),("dropback_epa","no_blitz"),
       ("epa_per_play","is_play_action_1"),("epa_per_play","is_motion_1")]

def fit_snapshot(f,teams,alpha=8.,min_n=30):
    """Effects centered on league mean. Defensive output is production allowed.
    Report raw rate, adjusted rate, and actual observed opportunities separately.
    """
    f=f.loc[f.denominator.gt(0)&f.numerator.notna()&f.team.isin(teams)&f.opponent_team.isin(teams)].copy()
    if f.empty:return pd.DataFrame()
    f["y"]=f.numerator/f.denominator
    f=f.loc[np.isfinite(f.y)]
    if f.empty:return pd.DataFrame()
    index={t:i for i,t in enumerate(teams)};n=len(teams)
    X=np.zeros((len(f),2*n))
    X[np.arange(len(f)),f.team.map(index).to_numpy(dtype=int)]=1.
    X[np.arange(len(f)),n+f.opponent_team.map(index).to_numpy(dtype=int)]=1.
    w=f.denominator.to_numpy(dtype=float)*f.recency.to_numpy(dtype=float)
    avg=float(np.average(f.y,weights=w))
    model=Ridge(alpha=alpha,fit_intercept=False).fit(X,f.y-avg,sample_weight=w/w.mean())
    result=[]
    for side,col,coefs in [("offense","team",model.coef_[:n]),("defense","opponent_team",model.coef_[n:])]:
        for t,effect in zip(teams,coefs):
            v=f.loc[f[col].eq(t)];obs=float(v.denominator.sum())
            result.append({"team":t,"side":side,"league_mean":avg,"observed_n":obs,
                "games":int(v.game_id.nunique()),"raw_rate":float(v.numerator.sum()/obs) if obs else np.nan,
                "adjusted_rate":avg+float(effect) if obs>=min_n else np.nan})
    return pd.DataFrame(result)

def snapshots(facts,schedule):
    s=schedule[["game_id","season","week","gameday"]].copy();s["gameday"]=pd.to_datetime(s.gameday)
    f=facts.loc[facts.role.eq("team")].merge(s[["game_id","gameday"]],on="game_id",validate="many_to_one")
    teams=sorted(set(f.team)|set(f.opponent_team));results=[]
    for (season,week),g in s.groupby(["season","week"]):
        # A conservative shared weekly cutoff; postponed games never enter a
        # snapshot before their actual calendar date.
        cutoff=g.gameday.min()
        prior=f.loc[f.gameday.lt(cutoff)&(f.season.ge(season-1))&((f.season<season)|(f.season.eq(season)&f.week.lt(week)))].copy()
        prior["recency"]=np.where(prior.season.eq(season),1.,.2)
        for metric,split in SPECS:
            x=prior.loc[prior.metric.eq(metric)&prior.split.eq(split)]
            if x.empty:continue
            r=fit_snapshot(x,teams)
            if r.empty:continue
            r["season"]=season;r["week"]=week;r["metric"]=metric;r["split"]=split;r["cutoff"]=cutoff
            results.append(r)
    return pd.concat(results,ignore_index=True)

def main():
    p=argparse.ArgumentParser();p.add_argument("--start",type=int,default=2014);p.add_argument("--end",type=int,required=True)
    p.add_argument("--facts-dir",default="reports/football_facts");p.add_argument("--output-dir",default="reports/football_adjusted")
    a=p.parse_args();configure_cache(Path(".nfl_cache"));out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True)
    years=list(range(a.start,a.end+1));s=normalize_schedule(load_nflverse_schedules(years).to_pandas())
    s=s.loc[s.game_type.eq("REG")&s.home_score.notna()&s.away_score.notna()]
    fs=[]
    for y in years:
        f=pd.read_parquet(Path(a.facts_dir)/f"facts_{y}.parquet")
        f=f.loc[f.role.eq("team")].copy()
        f=f.loc[(f.metric+"__"+f.split).isin([m+"__"+v for m,v in SPECS])]
        fs.append(f)
    f=pd.concat(fs,ignore_index=True);r=snapshots(f,s)
    r.to_parquet(out/"adjusted_snapshots.parquet",index=False)
    if r.duplicated(["season","week","team","side","metric","split"]).any():raise ValueError("Duplicate adjusted snapshot")
    report={"rows":len(r),"rating_specs":len(SPECS),"observed_ratings":int(r.adjusted_rate.notna().sum()),
          "method":"Opportunity-weighted additive offense/defense ridge; current season weight 1, prior season .2; minimum 30 observed opportunities; no future-week or same-date games.",
          "limitations":["Descriptive associations, not causal or validated incremental predictors.","No player availability adjustment or situational confounding control beyond selected splits.","Fixed shrinkage is a research choice, not optimized."]}
    (out/"adjusted_report.json").write_text(json.dumps(report,indent=2)+"\n")
    print("ADJUSTED_AUDIT",json.dumps(report),flush=True)
if __name__=="__main__":main()
