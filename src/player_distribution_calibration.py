"""Out-of-year marginal fantasy distribution calibration.
Fit residual distributions from 2025 archived pregame projections only.
Assess official full-PPR outcomes in 2026 on identical direct-model candidates.
Calibrated marginal forecasts are NOT coherent football-stat game paths.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

KEY=["game_id","team","actor_id"]
THRESHOLDS=(0.,5.,10.,15.,20.,25.,30.)
COVERAGE=(.5,.8,.9)
VARIANTS=("raw","direct_residual","sim_residual","sim_scaled","half_raw_scaled")

def distribution(v,w):
    v=np.asarray(v,float);w=np.asarray(w,float)
    if len(v)==0 or v.shape!=w.shape or not np.isfinite(v).all() or not np.isfinite(w).all() or (w<0).any() or w.sum()<=0:raise ValueError("Invalid probability distribution")
    ix=np.argsort(v,kind="stable")
    return v[ix],w[ix]/w.sum()

def quantile(v,w,p):
    return float(v[min(len(v)-1,np.searchsorted(np.cumsum(w),p,side="left"))])

def crps_sorted(v,w,y):
    # O(n) weighted CRPS after sorting, including duplicate values.
    prev=np.cumsum(w)-w
    return float(w@abs(v-y)-np.sum(w*v*(2*prev+w-1)))

def summaries(v,w,y,rng):
    v,w=distribution(v,w)
    mu=float(w@v)
    ans=dict(pred=mu,mae=abs(mu-y),bias=mu-y,crps=crps_sorted(v,w,y),
             pit=float(w[v<y].sum()+rng.random()*w[v==y].sum()))
    for p in COVERAGE:
        lo=quantile(v,w,(1-p)/2);hi=quantile(v,w,(1+p)/2)
        k=str(int(100*p))
        ans["covered"+k]=int(lo<=y<=hi);ans["width"+k]=hi-lo
        # Proper central interval score penalizes missed tails.
        ans["interval_score"+k]=hi-lo+2/(1-p)*(max(lo-y,0)+max(y-hi,0))
    for t in THRESHOLDS:
        k=str(int(t));prob=float(w[v>t].sum());obs=int(y>t)
        ans["prob"+k]=prob;ans["event"+k]=obs;ans["brier"+k]=(prob-obs)**2
    ans["mean_brier"]=float(np.mean([ans["brier"+str(int(t))] for t in THRESHOLDS]))
    return ans

def calibrators(train):
    if len(train)<50:raise ValueError("Insufficient earlier-year calibration")
    if not train.season.eq(2025).all():raise ValueError("Calibration leakage")
    err=train.actual.to_numpy()-train.pred.to_numpy()
    return dict(direct_residual=train.actual.to_numpy()-train.direct.to_numpy(),
                sim_residual=err,sim_scaled=err/np.maximum(2.,train.sd.to_numpy()))

def forecasts(v,w,mu,direct,sd,cal):
    scale=max(2.,sd)
    d=direct+cal["direct_residual"];s=mu+cal["sim_residual"];z=mu+scale*cal["sim_scaled"]
    uniform=lambda a:np.full(len(a),1/len(a))
    return {"raw":(v,w),"direct_residual":(d,uniform(d)),"sim_residual":(s,uniform(s)),
            "sim_scaled":(z,uniform(z)),"half_raw_scaled":(np.r_[v,z],np.r_[.5*w,.5*uniform(z)])}

def evaluate(metrics,paths):
    m=metrics.loc[metrics.variant.eq("personnel")&metrics.cohort.eq("direct")].copy()
    if m.duplicated(KEY).any() or paths.duplicated(KEY+["draw"]).any():raise ValueError("Duplicate player paths")
    z=paths.merge(m[KEY],on=KEY,validate="many_to_one")
    if len(z)!=64*len(m):raise ValueError("Missing player draws")
    lookup={};moments=[]
    for key,g in z.groupby(KEY,sort=False):
        g=g.sort_values("draw")
        if not np.array_equal(g.draw,np.arange(64)):raise ValueError("Incomplete draw support")
        x,w=distribution(g.points,g.weight)
        mu=float(w@x);sd=float(np.sqrt(w@np.square(x-mu)))
        lookup[key]=(x,w)
        moments.append(dict(zip(KEY,key),sim_mean=mu,sd=sd))
    m=m.merge(pd.DataFrame(moments),on=KEY,validate="one_to_one")
    if not np.allclose(m.pred,m.sim_mean):raise ValueError("Archived means changed")
    if not np.isfinite(m[["actual","pred","direct","sd"]].to_numpy()).all():raise ValueError("Missing evaluation inputs")
    rows=[];saved=[]
    for pos,g in m.groupby("position"):
        cal=calibrators(g.loc[g.season.eq(2025)])
        for r in g.loc[g.season.eq(2026)].itertuples(index=False):
            key=(r.game_id,r.team,r.actor_id);v,w=lookup[key]
            for name,(a,b) in forecasts(v,w,r.pred,r.direct,r.sd,cal).items():
                seed=sum((i+1)*ord(c) for i,c in enumerate("".join(key)))
                result=summaries(a,b,r.actual,np.random.default_rng(seed))
                rows.append(dict(game_id=r.game_id,team=r.team,actor_id=r.actor_id,position=pos,week=int(r.week),recorded=bool(r.recorded),variant=name,actual=float(r.actual),direct=float(r.direct),**result))
        for name,values in cal.items():
            for value in values:saved.append(dict(position=pos,method=name,residual=float(value)))
    return pd.DataFrame(rows),pd.DataFrame(saved)

def aggregate(x):
    rng=np.random.default_rng(42);rows=[];thresholds=[];pit=[]
    for (pos,sample),g in pd.concat([x.assign(sample="all"),x.loc[x.recorded].assign(sample="recorded_only")]).groupby(["position","sample"]):
        p=g.pivot(index=KEY,columns="variant",values=["crps","mae","mean_brier","interval_score80"])
        if p.isna().any().any():raise ValueError("Unmatched evaluation")
        for name,h in g.groupby("variant"):
            row=dict(position=pos,sample=sample,variant=name,n=len(h),direct_mae=float(abs(h.direct-h.actual).mean()))
            for k in ("mae","bias","crps","mean_brier",*[prefix+str(int(100*q)) for q in COVERAGE for prefix in ("covered","width","interval_score")]):
                row[k]=float(h[k].mean())
            for k in ("crps","mae","mean_brier","interval_score80"):
                d=(p[k][name]-p[k].raw).groupby(level="game_id").agg(["sum","count"])
                ix=rng.integers(len(d),size=(1000,len(d)))
                boot=d["sum"].to_numpy()[ix].sum(axis=1)/d["count"].to_numpy()[ix].sum(axis=1)
                row[k+"_delta95"]=np.quantile(boot,[.025,.975]).tolist()
            rows.append(row)
            if sample=="all":
                counts=np.histogram(h.pit,bins=np.linspace(0,1,11))[0]
                pit.append(dict(position=pos,variant=name,n=len(h),bins=counts.tolist()))
                for t in THRESHOLDS:
                    k=str(int(t))
                    thresholds.append(dict(position=pos,variant=name,threshold=t,n=len(h),predicted=float(h["prob"+k].mean()),actual=float(h["event"+k].mean()),brier=float(h["brier"+k].mean())))
    return rows,thresholds,pit

def main():
    out=Path("reports/player_distribution_calibration");out.mkdir(parents=True,exist_ok=True)
    x,donors=evaluate(pd.read_parquet("reports/personnel_joint/metrics.parquet"),pd.read_parquet("reports/personnel_joint/personnel_paths.parquet"))
    r,t,p=aggregate(x)
    x.to_parquet(out/"player_scores.parquet",index=False);donors.to_parquet(out/"calibration_residuals.parquet",index=False)
    pd.DataFrame(r).to_csv(out/"comparisons.csv",index=False);pd.DataFrame(t).to_csv(out/"threshold_calibration.csv",index=False)
    (out/"report.json").write_text(json.dumps({"results":r,"thresholds":t,"pit":p,"limitations":["2025 held-out forecast residuals only, tested on 2026 full official PPR. Same direct-model cohort; newly named chart-only players excluded. Recorded-only is a descriptive outcome-conditioned sensitivity check, not deployable pregame filtering.","Raw 64 weighted regulation paths compared with additive empirical residual distributions around direct and simulated means, scale floor 2 fantasy points, fixed 50/50 raw-scaled mixture. Negative PPR possible; no artificial clipping. Calibrators may shift the mean.","Marginal probability forecasts only: no calibrated football stat paths or multivariate coherence claim. Uncertainty includes source scoring gaps; no guarantee of exchangeability over seasons. Paired game bootstrap, no adjustment for serial dependence or multiple comparisons. Retrospective repeatedly examined 2026, no external benchmarking or production promotion."]},indent=2)+"\n")
    print("DISTRIBUTION_CALIBRATION",json.dumps([v for v in r if v["sample"]=="all"]),flush=True)
    print("DISTRIBUTION_THRESHOLDS",json.dumps([v for v in t if v["threshold"] in (10.,20.)]),flush=True)
if __name__=="__main__":main()
