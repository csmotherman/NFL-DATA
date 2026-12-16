"""Hybrid regulation forecasting: statistical anchors and empirical score pairs.

Annual held-out ridge score anchors. Earlier-week histories only. Reweight
unchanged simulated score pairs towards anchor means with a soft moment
constraint. This calibrates score distributions, not saved game scripts.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from regulation_diagnostics import metrics
from nfl_edge import configure_cache,normalize_schedule
from schedule_loader import load_nflverse_schedules

BASIC=["epa_per_play","dropback_epa","designed_rush_epa","success_rate","sack_rate"]
Y=["home_points","away_points"]

def score_history(g):
    """Recent regulation scoring and concession means, prior date AND week."""
    out=[]
    for (year,week),test in g.groupby(["season","week"]):
        cut=test.gameday.min()
        h=g.loc[g.gameday.lt(cut)&g.season.ge(year-1)&((g.season<year)|(g.season.eq(year)&g.week.lt(week)))]
        teams=pd.concat([h[["game_id","gameday","home_team","home_points","away_points"]].rename(columns={"home_team":"team","home_points":"pf","away_points":"pa"}),
                         h[["game_id","gameday","away_team","away_points","home_points"]].rename(columns={"away_team":"team","away_points":"pf","home_points":"pa"})])
        teams=teams.sort_values(["gameday","game_id"])
        z=test[["game_id","home_team","away_team"]].copy()
        for w in (3,8):
            a=teams.groupby("team").tail(w).groupby("team")[["pf","pa"]].mean()
            for side in ("home","away"):
                for k in ("pf","pa"):z[f"{side}_{k}_{w}"]=z[side+"_team"].map(a[k])
        out.append(z.drop(columns=["home_team","away_team"]))
    return pd.concat(out,ignore_index=True)

def feature_table(g,ratings,panel):
    z=g.merge(score_history(g),on="game_id",validate="one_to_one")
    score=[c for c in z if c.endswith(("_pf_3","_pf_8","_pa_3","_pa_8"))]
    p=panel.loc[panel.window.eq(8)&panel.feature.isin([m+"__all" for m in BASIC]),["game_id","team","feature","past_value"]]
    wide=p.pivot(index=["game_id","team"],columns="feature",values="past_value").reset_index()
    for side in ("home","away"):
        a=wide.rename(columns={"team":side+"_team",**{m+"__all":side+"_raw_"+m for m in BASIC}})
        z=z.merge(a,on=["game_id",side+"_team"],how="left",validate="one_to_one")
    r=ratings.loc[ratings.split.eq("all")&ratings.metric.isin(BASIC)].copy()
    r["feature"]=r.side+"_"+r.metric
    r=r.pivot(index=["season","week","team"],columns="feature",values="adjusted_rate").reset_index()
    for side in ("home","away"):
        a=r.rename(columns={"team":side+"_team",**{c:side+"_adjusted_"+c for c in r if c not in ("season","week","team")}})
        z=z.merge(a,on=["season","week",side+"_team"],how="left",validate="many_to_one")
    core=score+[c for c in z if "_raw_" in c or "_adjusted_" in c]
    if not score or len(core)<=len(score):raise ValueError("Missing anchor features")
    return z,{"score_anchor":score,"efficiency_anchor":core}

def anchor_predictions(z,groups):
    rows=[]
    for year in sorted(z.season.unique()):
        if year<2023:continue
        tr=z.loc[z.season.between(year-3,year-1)]
        te=z.loc[z.season.eq(year)]
        if len(tr)<200 or te.empty:continue
        for name,cols in groups.items():
            use=[c for c in cols if tr[c].notna().sum()>=30 and tr[c].nunique()>1]
            model=make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),Ridge(alpha=100.))
            model.fit(tr[use],tr[Y])
            a=np.maximum(0,model.predict(te[use]))
            v=te[["game_id","season","week","gameday"]+Y].copy()
            v["variant"]=name;v["pred_home"]=a[:,0];v["pred_away"]=a[:,1];v["features"]=len(use)
            rows.append(v)
    return pd.concat(rows,ignore_index=True)

def anchor_weights(draws,target):
    """Dual of soft moment matching, with bounded standardized weights.

    Minimize log mean exp(f beta) - beta target + .5 lambda ||beta||².
    Positive lambda prevents collapsing finite simulated support.
    """
    a=np.asarray(draws,float)
    center=a.mean(axis=0);scale=np.maximum(a.std(axis=0),5.)
    f=(a-center)/scale;t=(np.asarray(target,float)-center)/scale
    lam=.5
    def obj(b):
        logits=f@b
        w=np.exp(logits-logsumexp(logits))
        return float(logsumexp(logits)-np.log(len(a))-b@t+.5*lam*(b@b)),f.T@w-t+lam*b
    opt=minimize(obj,np.zeros(2),jac=True,method="L-BFGS-B",bounds=[(-1.5,1.5)]*2)
    if not opt.success or not np.isfinite(opt.x).all():raise ValueError("Weight fit failed: "+str(opt.message))
    logits=f@opt.x;w=np.exp(logits-logsumexp(logits))
    return .95*w+.05/len(a)

def residual_distribution(anchor,history,rng,n=64):
    h=history[Y].to_numpy(float)-history[["pred_home","pred_away"]].to_numpy(float)
    # Paired historical OOF residuals, centered only using earlier seasons.
    h=h-h.mean(axis=0)
    return np.maximum(0,np.rint(anchor+h[rng.integers(len(h),size=n)]))

def evaluate(anchors,draws):
    if draws.duplicated(["game_id","variant","draw"]).any():raise ValueError("Duplicate draws")
    if anchors.duplicated(["game_id","variant"]).any():raise ValueError("Duplicate anchors")
    rows=[]
    rng=np.random.default_rng(42)
    for gid,g in draws.groupby("game_id"):
        a={k:v[["home","away"]].to_numpy(float) for k,v in g.groupby("variant")}
        if set(a)!={"score_baseline","recent_score_tilt"}:raise ValueError("Unmatched source models")
        p=anchors.loc[anchors.game_id.eq(gid)]
        if set(p.variant)!={"score_anchor","efficiency_anchor"}:raise ValueError("Missing anchors")
        r=p.iloc[0];year=int(r.season)
        if not p[Y].eq(r[Y],axis=1).all().all():raise ValueError("Outcome mismatch")
        margin=float(r.home_points-r.away_points);total=float(r.home_points+r.away_points)
        variants={k:(v,np.full(len(v),1/len(v)),None) for k,v in a.items()}
        for row in p.itertuples(index=False):
            target=np.array([row.pred_home,row.pred_away])
            h=anchors.loc[anchors.season.lt(year)&anchors.variant.eq(row.variant)]
            if len(h)<100:raise ValueError("Insufficient OOF residual history")
            d=residual_distribution(target,h,rng,len(a["score_baseline"]))
            variants[row.variant]=(d,np.full(len(d),1/len(d)),target)
            d=a["recent_score_tilt"]
            variants["hybrid_"+row.variant]=(d,anchor_weights(d,target),target)
        for name,(d,w,target) in variants.items():
            q={"season":year,"game_id":gid,"variant":name,"effective_draws":float(1/np.square(w).sum()),
               "anchor_gap":float(np.abs(w@d-target).mean()) if target is not None else np.nan}
            rows.append({**q,**metrics(d,w,margin,total)})
    return pd.DataFrame(rows)

def summarize(x):
    rows=[];rng=np.random.default_rng(42)
    for year,g in x.groupby("season"):
        base=g.loc[g.variant.eq("score_baseline")].set_index("game_id")
        for name,v in g.groupby("variant"):
            v=v.set_index("game_id")
            if set(v.index)!=set(base.index):raise ValueError("Unmatched games")
            row={"season":int(year),"variant":name,"games":len(v)}
            for k in ("margin_abs","total_abs","margin_crps","total_crps","result_brier","margin_bias","total_bias","margin_80","total_80","effective_draws","anchor_gap","tie_prob","actual_tie"):
                row[k]=float(v[k].mean()) if v[k].notna().any() else None
            for k in ("margin_crps","total_crps","result_brier"):
                d=(v[k]-base.reindex(v.index)[k]).to_numpy()
                ix=rng.integers(0,len(d),size=(1000,len(d)))
                row[k+"_vs_baseline_95"]=np.quantile(d[ix].mean(axis=1),[.025,.975]).tolist()
            rows.append(row)
    return rows

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--end",type=int,required=True);ap.add_argument("--output",default="reports/hybrid_anchor");a=ap.parse_args()
    configure_cache(Path(".nfl_cache"));out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    fs=[]
    for y in range(2020,a.end+1):
        s=normalize_schedule(load_nflverse_schedules([y]).to_pandas())
        s=s.loc[s.game_type.eq("REG")&s.home_score.notna()&s.away_score.notna(),["game_id","season","week","gameday","home_team","away_team"]].copy()
        s["gameday"]=pd.to_datetime(s.gameday)
        p=pd.read_csv(f"reports/half_boundary/score_partition_{y}.csv")
        fs.append(s.merge(p[["game_id"]+Y],on="game_id",validate="one_to_one"))
    g=pd.concat(fs,ignore_index=True)
    r=pd.read_parquet("reports/football_adjusted/adjusted_snapshots.parquet")
    p=pd.read_parquet("reports/football_research/pregame_feature_panel.parquet",columns=["game_id","team","window","feature","past_value"])
    z,groups=feature_table(g,r,p)
    anchors=anchor_predictions(z,groups)
    old=pd.read_parquet("reports/regulation_prototype/score_draws.parquet")
    new=pd.read_parquet("reports/regulation_adaptation/score_draws.parquet")
    draws=pd.concat([old.loc[old.variant.eq("score_baseline")],new.loc[new.variant.eq("recent_score_tilt")]],ignore_index=True)
    x=evaluate(anchors,draws);r=summarize(x)
    anchors.to_parquet(out/"anchor_predictions.parquet",index=False);x.to_parquet(out/"game_metrics.parquet",index=False);pd.DataFrame(r).to_csv(out/"comparisons.csv",index=False)
    print("HYBRID_ANCHOR_RESULTS",json.dumps(r),flush=True)
    (out/"report.json").write_text(json.dumps({"features":groups,"results":r,"limitations":["Regulation only, annual ridge fitted on previous three seasons, historical date/week cutoff for score and validated fact profiles. No live personnel or market inputs.","Statistical residual draws are rounded and clipped, not guaranteed NFL-feasible scores. Hybrid keeps original simulator score pairs unchanged but cannot create missing support or recover game scripts; no path traces saved.","Soft moment matching with fixed penalty, bounds and 5% uniform floor; anchor means not necessarily attained. 64 draws and prior-season residual resampling; Monte Carlo noise.","2025–26 exploratory comparisons already examined repeatedly; not untouched validation. No promotion."]},indent=2)+"\n")
if __name__=="__main__":main()
