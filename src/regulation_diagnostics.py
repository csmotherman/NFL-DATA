"""Diagnose regulation forecast distributions using saved draws.

No current-game outcomes enter forecasts. Blending weights are fitted only on
earlier seasons' out-of-sample draw distributions. No independent resampling
of home and away scores. Exploratory retrospective analysis, not deployment.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd

MODELS=("score_baseline","context","context_units")
KEY=["season","game_id"]
def crps_parts(a,b,y):
    # E|X-y|, E|Y-y|, E|X-X'|, E|Y-Y'|, E|X-Y|.
    a=np.asarray(a,float);b=np.asarray(b,float)
    return np.array([np.abs(a-y).mean(),np.abs(b-y).mean(),
        np.abs(a[:,None]-a).mean(),np.abs(b[:,None]-b).mean(),np.abs(a[:,None]-b).mean()])
def mix_crps(parts,w):
    a,b,aa,bb,ab=np.moveaxis(np.asarray(parts),-1,0)
    return (1-w)*a+w*b-.5*((1-w)**2*aa+w*w*bb+2*w*(1-w)*ab)

def fit_weight(parts):
    # Quadratic CRPS of a finite empirical mixture. Shared weight for
    # margin and total, both in points, bounded to a convex combination.
    p=np.asarray(parts,float)
    a,b,aa,bb,ab=p.mean(axis=0)
    linear=b-a+aa-ab
    quadratic=ab-.5*(aa+bb)
    return float(np.clip(-linear/(2*quadratic),0,1)) if quadratic>1e-12 else float(linear<0)

def weighted_quantile(a,w,q):
    order=np.argsort(a);a=np.asarray(a)[order];w=np.asarray(w)[order]
    return float(a[min(np.searchsorted(np.cumsum(w),q,side="left"),len(a)-1)])

def metrics(a,w,margin,total):
    m=a[:,0]-a[:,1];t=a.sum(axis=1)
    pm=float(w@m);pt=float(w@t)
    prob=np.array([w[m<0].sum(),w[m==0].sum(),w[m>0].sum()])
    cls=0 if margin<0 else 1 if margin==0 else 2
    # Fixed tiny floor: finite predictive mixtures, not calibrated probs.
    pp=.997*prob+.001
    def loss(v,y):
        return float(w@np.abs(v-y)-.5*(w@np.abs(v[:,None]-v[None,:])@w))
    return {"margin_abs":abs(pm-margin),"total_abs":abs(pt-total),"margin_bias":pm-margin,"total_bias":pt-total,
            "margin_crps":loss(m,margin),"total_crps":loss(t,total),
            "margin_sd":float(np.sqrt(w@(m-pm)**2)),"total_sd":float(np.sqrt(w@(t-pt)**2)),
            "margin_resid_sq":float((pm-margin)**2),"total_resid_sq":float((pt-total)**2),
            "margin_80":float(weighted_quantile(m,w,.1)<=margin<=weighted_quantile(m,w,.9)),
            "total_80":float(weighted_quantile(t,w,.1)<=total<=weighted_quantile(t,w,.9)),
            "tie_prob":float(prob[1]),"actual_tie":float(margin==0),"home_win_prob":float(prob[2]),"actual_home_win":float(margin>0),
            "result_brier":float(np.square(pp-np.eye(3)[cls]).sum()),"result_logloss":float(-np.log(pp[cls])),
            "pred_home":float(w@a[:,0]),"pred_away":float(w@a[:,1]),"actual_home":float((total+margin)/2),"actual_away":float((total-margin)/2)}
def prepare(draws,truth):
    if draws.duplicated(KEY+["variant","draw"]).any():raise ValueError("Duplicate score draw")
    if truth.groupby(KEY)[["actual_margin","actual_total"]].nunique(dropna=False).gt(1).any().any():raise ValueError("Conflicting truth")
    actual=truth[KEY+["actual_margin","actual_total"]].drop_duplicates()
    if actual.duplicated(KEY).any():raise ValueError("Duplicate truth")
    lookup={(int(r.season),r.game_id):(float(r.actual_margin),float(r.actual_total)) for r in actual.itertuples(index=False)}
    result=[]
    for (season,gid),g in draws.groupby(KEY):
        if (int(season),gid) not in lookup:raise ValueError("No truth")
        a={k:z[["home","away"]].to_numpy(float) for k,z in g.groupby("variant")}
        if set(a)!=set(MODELS) or len({len(v) for v in a.values()})!=1:raise ValueError("Unmatched models")
        if any((v<0).any() or not np.isfinite(v).all() for v in a.values()):raise ValueError("Invalid score draws")
        m,t=lookup[(int(season),gid)]
        result.append((int(season),gid,a,m,t))
    if len(result)!=len(actual):raise ValueError("Missing games")
    return result
def evaluate(games):
    parts=[];rows=[];weights=[]
    for year,gid,a,m,t in games:
        base=a["score_baseline"]
        for k in MODELS[1:]:
            b=a[k]
            p=(crps_parts(base[:,0]-base[:,1],b[:,0]-b[:,1],m)+crps_parts(base.sum(axis=1),b.sum(axis=1),t))/2
            parts.append((year,k,p))
    for year in sorted({g[0] for g in games}):
        for k in MODELS[1:]:
            h=[p for y,n,p in parts if y<year and n==k]
            if h:weights.append({"season":year,"model":k,"weight_simulation":fit_weight(h),"training_games":len(h)})
    wm={(r["season"],r["model"]):r["weight_simulation"] for r in weights}
    for year,gid,a,m,t in games:
        for k,d in a.items():
            rows.append({"season":year,"game_id":gid,"variant":k,**metrics(d,np.full(len(d),1/len(d)),m,t)})
        for k in MODELS[1:]:
            if (year,k) not in wm:continue
            w=wm[(year,k)];d=np.vstack([a["score_baseline"],a[k]])
            prob=np.r_[np.full(len(a["score_baseline"]),(1-w)/len(a["score_baseline"])),np.full(len(a[k]),w/len(a[k]))]
            rows.append({"season":year,"game_id":gid,"variant":"blend_"+k,**metrics(d,prob,m,t)})
    return pd.DataFrame(rows),weights
def summarize(x):
    rows=[];rng=np.random.default_rng(44)
    for year,g in x.groupby("season"):
        b=g.loc[g.variant.eq("score_baseline")].set_index("game_id")
        for name,v in g.groupby("variant"):
            v=v.set_index("game_id")
            if set(v.index)!=set(b.index):raise ValueError("Unmatched evaluation")
            b2=b.reindex(v.index)
            r={"season":int(year),"variant":name,"games":len(v)}
            for metric in v.select_dtypes(include="number").columns:
                if metric=="season":continue
                r[metric]=float(v[metric].mean())
            for metric in ("margin_crps","total_crps","margin_abs","total_abs","result_brier"):
                d=(v[metric]-b2[metric]).to_numpy()
                ix=rng.integers(0,len(d),size=(1000,len(d)))
                r[metric+"_delta_95"]=[float(q) for q in np.quantile(d[ix].mean(axis=1),[.025,.975])]
            rows.append(r)
    return rows
def main():
    p=argparse.ArgumentParser();p.add_argument("--input",default="reports/regulation_prototype");p.add_argument("--output-dir",default="reports/regulation_diagnostics");a=p.parse_args()
    src=Path(a.input);out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True)
    x,weights=evaluate(prepare(pd.read_parquet(src/"score_draws.parquet"),pd.read_csv(src/"game_predictions.csv")))
    r=summarize(x);x.to_parquet(out/"game_metrics.parquet",index=False);pd.DataFrame(r).to_csv(out/"comparisons.csv",index=False)
    (out/"report.json").write_text(json.dumps({"results":r,"blend_weights":weights,"limitations":["Regulation only. Prior-season blend fits empirical CRPS on stored finite ensembles, equal weight to margin and total, no independent score resampling.","Only 2025 available to train 2026 weights; repeated research selection and serial dependence not covered by game bootstrap.","Empirical CRPS includes diagonal terms; differs slightly from unbiased ensemble CRPS in prototype. Fixed .001 result-probability floor. No production calibration or promotion."]},indent=2)+"\n")
    print("REGULATION_DIAGNOSTICS",json.dumps(r),flush=True);print("REGULATION_BLEND_WEIGHTS",json.dumps(weights),flush=True)
if __name__=="__main__":main()
