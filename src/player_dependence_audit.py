"""Evaluate joint fantasy score distributions on held-out game paths.
Pregame candidate ranks only. Compare joint vs independent margins on the
same binary co-exceedance events, plus residual covariance calibration.
Do not change coherent underlying game paths to improve marginal scores.
"""
from pathlib import Path
import json
from itertools import combinations
import numpy as np
import pandas as pd
from script_player_allocation import crps

KEY=["game_id","team","actor_id"]
LEVELS=(.25,.5,.75)

def quantile(x,w,q):
    ix=np.argsort(x,kind="stable")
    return float(x[ix[min(len(x)-1,np.searchsorted(np.cumsum(w[ix]),q,side="left"))]])

def pair_type(a,b):
    pos=sorted([a.position,b.position])
    return ("same_" if a.team==b.team else "opp_")+"_".join(pos)

def pair_metrics(x,y,w,a,b,cut_a,cut_b):
    u=x>cut_a;v=y>cut_b;pa=float(w@u);pb=float(w@v)
    joint=float(w@(u&v));ind=pa*pb
    obs=int(a>cut_a and b>cut_b)
    # Proper score for the entire 2x2 table, not only both-over.
    j=np.array([1-pa-pb+joint,pa-joint,pb-joint,joint])
    i=np.array([(1-pa)*(1-pb),pa*(1-pb),(1-pa)*pb,ind])
    outcome=np.zeros(4);outcome[int(a>cut_a)+2*int(b>cut_b)]=1
    return dict(joint=joint,independent=ind,observed=obs,pa=pa,pb=pb,obs_a=int(a>cut_a),obs_b=int(b>cut_b),
                joint_brier=float((joint-obs)**2),ind_brier=float((ind-obs)**2),
                joint_multi=float(np.square(j-outcome).sum()),ind_multi=float(np.square(i-outcome).sum()),
                multi_cross=float(2*(i-outcome)@(j-i)),multi_quad=float(np.square(j-i).sum()))

def build(metrics,paths):
    m=metrics.loc[metrics.variant.eq("personnel")&metrics.cohort.eq("direct")].copy()
    if m.duplicated(KEY).any() or paths.duplicated(KEY+["draw"]).any():raise ValueError("Duplicate forecasts")
    z=paths.merge(m[KEY+["season","week","position","actual","pred","direct"]],on=KEY,validate="many_to_one")
    if len(z)!=64*len(m):raise ValueError("Missing paths")
    lookup={}
    for key,g in z.groupby(KEY,sort=False):
        g=g.sort_values("draw");w=g.weight.to_numpy(float);x=g.points.to_numpy(float)
        if len(w)!=64 or not np.array_equal(g.draw,np.arange(64)) or not np.isfinite(x).all() or (w<0).any() or not np.isclose(w.sum(),1):raise ValueError("Invalid draw support")
        if not np.isclose(w@x,g.pred.iloc[0]):raise ValueError("Mean mismatch")
        lookup[key]=(x,w)
    rows=[]
    for gid,g in m.groupby("game_id"):
        # Rank by frozen personnel expected points, never by actual result.
        # At most 1 QB, 2 RB, 3 WR, 1 TE per team; avoids backup-heavy pairs.
        selected=[]
        for (_,pos),h in g.groupby(["team","position"]):
            selected.extend(h.sort_values(["pred","actor_id"],ascending=[False,True]).head({"QB":1,"RB":2,"WR":3,"TE":1}[pos]).itertuples(index=False))
        for a,b in combinations(selected,2):
            x,w=lookup[(gid,a.team,a.actor_id)];y,v=lookup[(gid,b.team,b.actor_id)]
            if not np.allclose(w,v):raise ValueError("Unaligned game weights")
            mx=w@x;my=w@y;sx=np.sqrt(w@np.square(x-mx));sy=np.sqrt(w@np.square(y-my))
            # Standardize residuals by forecast scale (floor for near-zero
            # variance). This distinguishes within-game dependence from
            # correlation driven by differences in projected player quality.
            sx=max(2.,float(sx));sy=max(2.,float(sy))
            rx=(a.actual-mx)/sx;ry=(b.actual-my)/sy
            cov=float(w@((x-mx)*(y-my))/(sx*sy))
            for q in LEVELS:
                ca=quantile(x,w,q);cb=quantile(y,w,q)
                v=pair_metrics(x,y,w,a.actual,b.actual,ca,cb)
                rows.append(dict(season=int(a.season),week=int(a.week),game_id=gid,category=pair_type(a,b),actor_a=a.actor_id,actor_b=b.actor_id,team_a=a.team,team_b=b.team,quantile=q,resid_a=float(rx),resid_b=float(ry),sim_cov=cov,**v))
    return pd.DataFrame(rows)

def fit_alpha(g):
    # Shrink dependence toward independence, preserving marginals and valid
    # joint probabilities. Optimize quadratic multiclass Brier loss on 2025.
    den=float(g.multi_quad.sum())
    return float(np.clip(-g.multi_cross.sum()/(2*den),0,1)) if den>1e-12 else 0.

def summarize(x):
    rng=np.random.default_rng(42);rows=[]
    for (cat,q),g in x.groupby(["category","quantile"]):
        tr=g.loc[g.season.eq(2025)]
        if len(tr)<50:continue
        alpha=fit_alpha(tr)
        for year,h in g.groupby("season"):
            if len(h)<30:continue
            # Calibration tested on 2026 only; 2025 fit is descriptive.
            raw=h.joint_multi.to_numpy();ind=h.ind_multi.to_numpy()
            blend=ind+alpha*h.multi_cross.to_numpy()+alpha**2*h.multi_quad.to_numpy()
            d=h.assign(raw_delta=raw-ind,blend_delta=blend-ind).groupby("game_id")[["raw_delta","blend_delta"]].sum()
            n=h.groupby("game_id").size().reindex(d.index).to_numpy()
            ix=rng.integers(len(d),size=(1000,len(d)))
            ci=np.quantile(d.to_numpy()[ix].sum(axis=1)/n[ix].sum(axis=1)[:,None],[.025,.975],axis=0)
            rows.append(dict(season=int(year),category=cat,quantile=float(q),pairs=len(h),games=len(d),joint_brier=float(h.joint_brier.mean()),ind_brier=float(h.ind_brier.mean()),
                joint_multi=float(raw.mean()),ind_multi=float(ind.mean()),blend_multi=float(blend.mean()) if year==2026 else None,
                raw_delta95=ci[:,0].tolist(),blend_delta95=ci[:,1].tolist() if year==2026 else None,alpha=alpha,
                expected_joint=float(h.joint.mean()),expected_independent=float(h.independent.mean()),actual_joint=float(h.observed.mean()),
                predicted_a=float(h.pa.mean()),observed_a=float(h.obs_a.mean()),predicted_b=float(h.pb.mean()),observed_b=float(h.obs_b.mean()),
                normalized_sim_cov=float(h.sim_cov.mean()),normalized_actual_cross=float((h.resid_a*h.resid_b).mean()),
                normalized_actual_cov=float((h.resid_a*h.resid_b).mean()-h.resid_a.mean()*h.resid_b.mean())))
    return rows

def main():
    out=Path("reports/player_dependence");out.mkdir(parents=True,exist_ok=True)
    m=pd.read_parquet("reports/personnel_joint/metrics.parquet")
    p=pd.read_parquet("reports/personnel_joint/personnel_paths.parquet")
    x=build(m,p);r=summarize(x)
    x.to_parquet(out/"pair_scores.parquet",index=False);pd.DataFrame(r).to_csv(out/"comparisons.csv",index=False)
    (out/"report.json").write_text(json.dumps({"results":r,"limitations":["Direct-model candidate cohort, selected by pregame personnel means (top 1 QB, 2 RB, 3 WR, 1 TE per team). Selection excludes newly named chart-only players. Missing official stat rows counted as zero as in upstream audit, not confirmed inactivity.","Binary events strictly above weighted forecast quantiles; discrete ties alter marginal event frequencies. Four-outcome Brier score tests dependence while holding model marginals fixed. Joint probability error can still reflect marginal miscalibration. Normalized residual cross-products are not causal or exact player-specific correlations.","Shrinkage toward independence learned on 2025 per category and quantile, evaluated on 2026. This is a pairwise probability diagnostic, not a globally coherent new simulation. Game bootstrap handles within-game pairs but not serial dependence or multiplicity. Repeated retrospective seasons, incomplete official scoring and no production changes."]},indent=2)+"\n")
    print("PLAYER_DEPENDENCE",json.dumps([v for v in r if v["season"]==2026 and v["quantile"]==.5]),flush=True)
    print("PLAYER_TAIL_DEPENDENCE",json.dumps([v for v in r if v["season"]==2026 and v["quantile"]==.75]),flush=True)
if __name__=="__main__":main()
