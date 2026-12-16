"""Test within-game scoring residual persistence and score-pair calibration.

Two distinct experiments: (1) retrospective conditional half residuals,
not a halftime or pregame forecast; (2) prior-season fitted empirical
reweighting of whole simulated regulation score pairs, no edited scores.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import Ridge
from regulation_diagnostics import prepare,metrics

KEY=["game_id","half","start_play_id"]
def half_residuals(x,states):
    x=x.loc[x.variant.eq("context_units")].copy()
    if x.duplicated(KEY).any() or states.duplicated(KEY).any():raise ValueError("Duplicate interval key")
    z=x.merge(states[KEY+["start_team"]],on=KEY,how="left",validate="one_to_one")
    if z.start_team.isna().any():raise ValueError("Unmatched interval orientation")
    # Stable within-game reference team; not a home-field designation.
    first=z.sort_values(["game_id","half","start_play_id"]).groupby("game_id").start_team.first()
    ref=z.game_id.map(first)
    off=z.actual_off_points-z.pred_off_points
    total=z.actual_points-z.pred_points
    z["total_resid"]=total
    z["contrast_resid"]=(2*off-total)*np.where(z.start_team.eq(ref),1.,-1.)
    h=z.groupby(["season","game_id","half"])[["total_resid","contrast_resid"]].sum().reset_index()
    p=h.pivot(index=["season","game_id"],columns="half",values=["total_resid","contrast_resid"]).dropna()
    p.columns=[f"{k}_{half}" for k,half in p.columns]
    return p.reset_index()

def residual_study(p):
    cols=["total_resid_1","contrast_resid_1"];targets=["total_resid_2","contrast_resid_2"]
    rows=[];rng=np.random.default_rng(42)
    for year in sorted(p.season.unique()):
        g=p.loc[p.season.eq(year)]
        h=p.loc[p.season.lt(year)]
        corr=g[cols+targets].corr().loc[cols,targets].to_numpy()
        r={"season":int(year),"games":len(g),"cross_half_corr":corr.tolist()}
        if len(h)>=100:
            # Fixed regularization; no second-half actual input at prediction.
            model=Ridge(alpha=1000).fit(h[cols],h[targets])
            y=g[targets].to_numpy();pred=model.predict(g[cols]);base=np.tile(h[targets].mean().to_numpy(),(len(g),1))
            d=(pred-y)**2-(base-y)**2
            ix=rng.integers(len(g),size=(1000,len(g)))
            r.update({"training_games":len(h),"coefficients":model.coef_.tolist(),
                "baseline_mse":np.square(base-y).mean(axis=0).tolist(),
                "residual_model_mse":np.square(pred-y).mean(axis=0).tolist(),
                "paired_delta_95":np.quantile(d[ix].mean(axis=1),[.025,.975],axis=0).T.tolist()})
        rows.append(r)
    return rows

def score_features(a):
    m=a[:,0]-a[:,1];t=a.sum(axis=1)
    # Center within predictive ensemble, use fixed floors for narrow draws.
    u=(m-m.mean())/max(m.std(),5.);v=(t-t.mean())/max(t.std(),5.)
    return np.column_stack([u,v,u*u-1,v*v-1])

def weights(a,beta):
    z=np.clip(score_features(a)@np.asarray(beta,float),-8,8)
    w=np.exp(z-z.max());w/=w.sum()
    # Fixed mixture protects finite-ensemble support and limits collapse.
    return .85*w+.15/len(a)

def training_arrays(games,variant):
    arrays=[]
    for _,_,a,m,t in games:
        d=a[variant];v=np.column_stack([d[:,0]-d[:,1],d.sum(axis=1)])
        linear=np.abs(v-np.array([m,t])).mean(axis=1)
        pair=np.abs(v[:,None,:]-v[None,:,:]).mean(axis=2)
        arrays.append((d,linear,pair))
    return arrays

def fit_beta(games,variant):
    a=training_arrays(games,variant)
    ds=np.stack([x[0] for x in a]);f=np.stack([score_features(x) for x in ds])
    lin=np.stack([x[1] for x in a]);pair=np.stack([x[2] for x in a])
    def objective(beta):
        z=np.clip(f@beta,-8,8);z-=z.max(axis=1,keepdims=True)
        w=np.exp(z);w/=w.sum(axis=1,keepdims=True);w=.85*w+.15/w.shape[1]
        loss=np.einsum("ij,ij->i",w,lin)-.5*np.einsum("ij,ijk,ik->i",w,pair,w)
        return float(loss.mean()+.10*np.square(beta).sum())
    opt=minimize(objective,np.zeros(4),method="L-BFGS-B",bounds=[(-.6,.6),(-.6,.6),(-.25,.25),(-.25,.25)])
    if not opt.success or not np.isfinite(opt.x).all():raise ValueError("Calibration optimizer failed: "+str(opt.message))
    return opt.x

def calibration(games):
    rows=[];params=[]
    for year in sorted({r[0] for r in games}):
        h=[g for g in games if g[0]<year];test=[g for g in games if g[0]==year]
        if len(h)<100:continue
        variant="context_units"
        beta=fit_beta(h,variant)
        params.append({"season":year,"training_games":len(h),"beta":beta.tolist()})
        for _,gid,a,m,t in test:
            for name,d,w in (("score_baseline",a["score_baseline"],np.full(len(a["score_baseline"]),1/len(a["score_baseline"]))),
                             ("context_units",a[variant],np.full(len(a[variant]),1/len(a[variant]))),
                             ("reweighted_pairs",a[variant],weights(a[variant],beta))):
                rows.append({"season":year,"game_id":gid,"variant":name,"effective_draws":float(1/np.square(w).sum()),**metrics(d,w,m,t)})
    return pd.DataFrame(rows),params

def summarize(x):
    rows=[];rng=np.random.default_rng(42)
    for year,g in x.groupby("season"):
        b=g.loc[g.variant.eq("context_units")].set_index("game_id")
        for name,v in g.groupby("variant"):
            v=v.set_index("game_id")
            if set(v.index)!=set(b.index):raise ValueError("Unmatched games")
            q={"season":int(year),"variant":name,"games":len(v)}
            for k in ["margin_crps","total_crps","margin_abs","total_abs","margin_bias","total_bias","margin_sd","total_sd","margin_80","total_80","tie_prob","actual_tie","result_brier","effective_draws"]:
                q[k]=float(v[k].mean())
            for k in ("margin_crps","total_crps","result_brier"):
                d=(v[k]-b.reindex(v.index)[k]).to_numpy();ix=rng.integers(len(d),size=(1000,len(d)))
                q[k+"_delta_vs_units_95"]=np.quantile(d[ix].mean(axis=1),[.025,.975]).tolist()
            rows.append(q)
    return rows

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--input",default="reports/regulation_prototype");ap.add_argument("--bias",default="reports/scoring_bias/observed_state_expectations.parquet");ap.add_argument("--half",default="reports/half_boundary");ap.add_argument("--output",default="reports/game_dependence");a=ap.parse_args()
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    bias=pd.read_parquet(a.bias)
    states=pd.concat([pd.read_parquet(Path(a.half)/f"half_intervals_{y}.parquet") for y in sorted(bias.season.unique())],ignore_index=True)
    states=states.loc[states.kind.ne("opening")]
    half=half_residuals(bias,states);res=residual_study(half)
    src=Path(a.input);games=prepare(pd.read_parquet(src/"score_draws.parquet"),pd.read_csv(src/"game_predictions.csv"))
    x,params=calibration(games);r=summarize(x)
    half.to_csv(out/"half_residuals.csv",index=False);x.to_parquet(out/"game_metrics.parquet",index=False);pd.DataFrame(r).to_csv(out/"comparisons.csv",index=False)
    (out/"report.json").write_text(json.dumps({"half_residuals":res,"calibration":r,"parameters":params,"limitations":["Half residuals use actual candidate starts, observed scores, and realized interval counts; persistence is descriptive conditional evidence, not a usable halftime forecast or causal latent factor.","Calibration uses only 2025 to fit four bounded score-pair weights for 2026; regularization and weight floor fixed exploratory choices. Reweights existing score pairs, not underlying drive paths; cannot generate outcomes outside finite 64-draw support.","Original simulator score draws only; adaptation experiment evaluated separately. Repeated retrospective analysis, no independent untouched future validation, no overtime or production promotion."]},indent=2)+"\n")
    print("HALF_RESIDUAL_RESULTS",json.dumps(res),flush=True)
    print("PAIR_CALIBRATION_PARAMETERS",json.dumps(params),flush=True)
    print("PAIR_CALIBRATION_RESULTS",json.dumps(r),flush=True)
if __name__=="__main__":main()
