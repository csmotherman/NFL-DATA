"""Prior-only marginal PPR uncertainty tournament on archived Phase27 forecasts.
No simulation reruns; no independent-player samples passed off as joint games.
"""
from pathlib import Path
import hashlib,json,time,unittest
import numpy as np
import pandas as pd
from scipy.special import ndtri
from chronology_audit import kickoff_utc
from team_play_policy_research import release_history

KEY=["game_id","team","player_id"]
MODELS=["component","blend75","decay3_out"]
Q=(np.arange(199)+.5)/199
Z=ndtri(Q)
BINS=[-np.inf,2,5,10,15,20,30,np.inf]
BASE="normal_role"
def prepare(x):
    if x.duplicated(KEY+["model"]).any():raise ValueError("Duplicate archived forecasts")
    a=x.loc[x.model.eq("component"),KEY+["season","week","prior_pos","actual","out_flag","active_prior","last6"]].copy()
    b=x.loc[x.model.isin(MODELS)].pivot(index=KEY,columns="model",values="pred").reset_index()
    a=a.merge(b,on=KEY,how="outer",validate="one_to_one")
    if a.isna().any().any() or not np.isfinite(a[MODELS+["actual"]].to_numpy()).all():raise ValueError("Missing predictions")
    return a

def weighted_quantile(x,w,q=Q):
    ix=np.argsort(x);x=np.asarray(x)[ix];w=np.asarray(w)[ix]
    if len(x)==0 or w.sum()<=0:raise ValueError("Empty empirical distribution")
    return np.interp(q,(np.cumsum(w)-.5*w)/w.sum(),x)

def scores(draw,actual):
    # Equal-weight quantile quadrature, exact CRPS for represented discrete law.
    v=np.sort(np.asarray(draw,float),axis=1);y=np.asarray(actual,float)
    n=v.shape[1]
    crps=np.abs(v-y[:,None]).mean(1)-v@((2*np.arange(n)-n+1)/n**2)
    lo,med,hi=np.quantile(v,[.1,.5,.9],axis=1)
    return dict(crps=crps,mean=v.mean(1),p10=lo,p50=med,p90=hi,
      cover80=(y>=lo)&(y<=hi),width80=hi-lo,below10=y<lo,above90=y>hi,
      prob10=(v>=10).mean(1),prob20=(v>=20).mean(1),actual10=y>=10,actual20=y>=20,
      probzero=(v<=0).mean(1),actualzero=y<=0)

def evaluate(a,s):
    rows=[]
    for (yr,wk),q in a.loc[a.season.ge(2020)].groupby(["season","week"],sort=True):
        ids=set(release_history(s,yr,wk))
        if ids&set(q.game_id):raise ValueError("Future exposure")
        h=a.loc[a.game_id.isin(ids)&~a.out_flag].copy()
        for pos,b in q.groupby("prior_pos"):
            p=h.loc[h.prior_pos.eq(pos)]
            if len(p)<100:raise ValueError("Insufficient historical role coverage")
            for anchor in ("component","blend75","decay3_out"):
                residual=p.actual.to_numpy()-p[anchor].to_numpy()
                mu=b[anchor].to_numpy(float)
                pb=np.digitize(p[anchor],BINS[1:-1]);qb=np.digitize(mu,BINS[1:-1])
                v={k:np.empty((len(b),len(Q))) for k in ("normal_role","empirical_role","empirical_local","analog_local")}
                v["normal_role"][:]=mu[:,None]+max(float(np.sqrt(np.mean(residual**2))),.1)*Z
                v["empirical_role"][:]=mu[:,None]+np.quantile(residual,Q)
                for k in np.unique(qb):
                    ix=np.flatnonzero(qb==k)
                    # Shrink local empirical distribution toward role-wide
                    # errors with 100 equivalent observations, all prior.
                    mask=pb==k;n=int(mask.sum())
                    w=np.full(len(p),100./len(p))+mask.astype(float)
                    err=weighted_quantile(residual,w)
                    v["empirical_local"][ix]=mu[ix,None]+err
                    # Analog outcome distribution conditional on predicted
                    # points, with smooth kernel and weak broad fallback.
                    for j in ix:
                        width=max(2.,.25*abs(mu[j]))
                        ww=np.exp(-.5*((p[anchor].to_numpy()-mu[j])/width)**2)+.01
                        v["analog_local"][j]=weighted_quantile(p.actual.to_numpy(),ww)
                for model,draw in v.items():
                    draw[b.out_flag.to_numpy()]=0.
                    z=b[KEY+["season","week","prior_pos","active_prior","out_flag","actual"]].copy()
                    z["anchor"]=anchor;z["model"]=model
                    for k,val in scores(draw,z.actual).items():z[k]=val
                    rows.append(z)
        if wk==1:print("PPR_DIST_SEASON",json.dumps(dict(season=int(yr),prior_games=len(ids))),flush=True)
    return pd.concat(rows,ignore_index=True)

def summarize(x):
    rows=[]
    for window,z in (("2020_24",x.loc[x.season.between(2020,2024)]),("2025",x.loc[x.season.eq(2025)]),("2026",x.loc[x.season.eq(2026)])):
        for seg,m in (("all",z),("prior5",z.loc[z.active_prior])):
            for role,g in [("ALL",m)]+[(p,m.loc[m.prior_pos.eq(p)]) for p in ("QB","RB","WR","TE")]:
                if g.empty:continue
                base=g.loc[g.anchor.eq("blend75")&g.model.eq(BASE),KEY+["crps"]].rename(columns={"crps":"base"})
                for (anchor,model),b in g.groupby(["anchor","model"]):
                    j=b.merge(base,on=KEY,validate="one_to_one")
                    if len(j)!=len(base) or len(j)!=len(b):raise ValueError("Unmatched distribution")
                    j["delta"]=j.crps-j.base
                    c=j.groupby(["season","week"])["delta"].agg(["sum","size"])
                    ix=np.random.default_rng(42).integers(len(c),size=(500,len(c)))
                    boot=c["sum"].to_numpy()[ix].sum(1)/c["size"].to_numpy()[ix].sum(1)
                    rows.append(dict(window=window,segment=seg,position=role,anchor=anchor,model=model,n=len(j),
                       crps=float(j.crps.mean()),mae=float((j["mean"]-j.actual).abs().mean()),bias=float((j["mean"]-j.actual).mean()),
                       coverage80=float(j.cover80.mean()),width80=float(j.width80.mean()),below10=float(j.below10.mean()),above90=float(j.above90.mean()),
                       brier10=float(((j.prob10-j.actual10.astype(float))**2).mean()),brier20=float(((j.prob20-j.actual20.astype(float))**2).mean()),
                       brierzero=float(((j.probzero-j.actualzero.astype(float))**2).mean()),delta=float(j.delta.mean()),ci=np.quantile(boot,[.025,.975]).tolist()))
    return rows

class Tests(unittest.TestCase):
    def test_crps(self):
        d=np.array([[0.,2.],[4.,4.]])
        np.testing.assert_allclose(scores(d,[1.,3.])["crps"],[.5,1.])
    def test_quantile(self):
        np.testing.assert_allclose(weighted_quantile([0,2],[1,1],np.array([.25,.75])),[0,2])
def main():
    root=Path("reports");out=root/"ppr_distribution";out.mkdir(parents=True,exist_ok=True)
    src=root/"ppr_research/ppr_predictions.parquet";sched=root/"feature_family_ablation/retrieved_schedule.parquet"
    a=prepare(pd.read_parquet(src));s=pd.read_parquet(sched);s["kickoff"]=kickoff_utc(s)
    if s.game_id.duplicated().any() or s.kickoff.isna().any():raise ValueError("Invalid schedule")
    tick=time.perf_counter();x=evaluate(a,s);x.to_parquet(out/"distribution_predictions.parquet",index=False)
    r=summarize(x);pd.DataFrame(r).to_csv(out/"comparisons.csv",index=False)
    report=dict(results=r,seconds=time.perf_counter()-tick,games=int(x.game_id.nunique()),sha256={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in (src,sched)},
      limitations=["2019 warmup, 2020–26 retrospective prior-only weekly calibration. Three archived PPR anchors and four marginal distributions, 199 midpoint quantile draws; CRPS approximate for continuous laws, exact for represented discrete sample.",
       "Role RMS normal, pooled residual empirical, local residual shrinkage and kernel-weighted empirical outcome analogs. Negative fantasy points permitted. Explicit OUT forecasts degenerate at zero; historical OUT only 2019–24.",
       "Coverage of central 80% interval includes boundary ties; may exceed nominal coverage for discrete zero-heavy outcomes. Prior5 chosen before game. No unseen player prediction, no joint correlations, no score conservation, no production change.",
       "Reused historical cohort and selected point models, not prospective holdout. No repeated game simulations."])
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("PPR_DIST_RESULTS",json.dumps([v for v in r if v["position"]=="ALL"]),flush=True)
    print("PPR_DIST_RUNTIME",json.dumps({"seconds":report["seconds"],"games":report["games"]}),flush=True)
if __name__=="__main__":
    import sys
    if "--self-test" in sys.argv:unittest.main(argv=[sys.argv[0]])
    else:main()
