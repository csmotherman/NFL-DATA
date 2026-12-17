"""Prior-only player opportunity stacking on archived Phase 21 forecasts.
Targets are historical usage shares, never actual target-game volume features.
Explicit unknown-player bucket is preserved. No simulation reruns.
"""
from pathlib import Path
import hashlib,json,time,unittest
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from chronology_audit import kickoff_utc
from team_play_policy_research import release_history

MODELS=["last_game","last3","last6","last8","decay2","decay4"]
MARKETS=["attempts","carries","targets"]
BASE={"attempts":"last_game","carries":"last_game","targets":"decay2"}
KEY=["game_id","team","metric","player_id"]
GROUP=["game_id","team","metric"]
EPS=1e-12

def prepare(x):
    if x.duplicated(KEY+["model"]).any() or set(x.model)!=set(MODELS):raise ValueError("Invalid archived panel")
    if not x.groupby(KEY).model.nunique().eq(len(MODELS)).all():raise ValueError("Incomplete model panel")
    z=x.loc[x.model.eq("last6"),KEY+["season","week","actual","actual_total","team_total_pred","unseen","zero_usage"]].copy()
    w=x.pivot(index=KEY,columns="model",values="share").reset_index()
    z=z.merge(w,on=KEY,validate="one_to_one")
    if z.isna().any().any():raise ValueError("Missing archived values")
    if not np.isfinite(z[MODELS].to_numpy()).all() or (z[MODELS]<0).any().any():raise ValueError("Invalid probabilities")
    np.testing.assert_allclose(z.groupby(GROUP)[MODELS].sum(),1.,atol=1e-8)
    np.testing.assert_allclose(z.groupby(GROUP).actual.sum(),z.groupby(GROUP).actual_total.first())
    if not z.groupby(GROUP).unseen.sum().eq(1).all():raise ValueError("Missing residual bucket")
    z["candidate_count"]=z.groupby(GROUP).unseen.transform("size")-1
    z["recent_change"]=z.last_game-z.last6
    z["short_change"]=z.last3-z.last8
    z["recent_rank"]=z.groupby(GROUP).last_game.rank(method="min",ascending=False)
    z["decay_rank"]=z.groupby(GROUP).decay2.rank(method="min",ascending=False)
    z["max_recent"]=z.groupby(GROUP).last_game.transform("max")
    z["max_decay"]=z.groupby(GROUP).decay2.transform("max")
    z["disagreement"]=z[MODELS].std(axis=1)
    for name in MODELS:z["log_"+name]=np.log(np.maximum(z[name],1e-5))
    return z

FEATURES=MODELS+["log_"+k for k in MODELS]+["unseen","week","candidate_count","recent_change","short_change","recent_rank","decay_rank","max_recent","max_decay","disagreement","team_total_pred"]

def normalize(z,v):
    v=np.maximum(np.asarray(v,float),EPS)
    if not np.isfinite(v).all():raise ValueError("Nonfinite prediction")
    t=pd.Series(v,index=z.index).groupby([z[k] for k in GROUP]).transform("sum")
    return v/t.to_numpy()

def preserve_reserve(z,v):
    # Retain the archived prior-only unknown mass while learning known-player
    # shares. Compare separately with freely learned reserve.
    v=np.maximum(np.asarray(v,float),EPS)
    known=z.unseen.eq(0).to_numpy()
    reserve=z.last6.where(z.unseen.eq(1),0).groupby([z[k] for k in GROUP]).transform("sum").to_numpy()
    total=pd.Series(np.where(known,v,0.),index=z.index).groupby([z[k] for k in GROUP]).transform("sum").to_numpy()
    return np.where(known,(1-reserve)*v/np.maximum(total,EPS),reserve)

def fit_predict(h,q,kind):
    h=h.loc[h.actual_total.gt(0)]
    y=h.actual.to_numpy()/h.actual_total.to_numpy()
    sw=h.actual_total.to_numpy()
    sw=sw/sw.mean()
    if kind=="poisson":
        m=make_pipeline(StandardScaler(),PoissonRegressor(alpha=.05,max_iter=200,tol=1e-7))
        m.fit(h[FEATURES],y,poissonregressor__sample_weight=sw)
    else:
        m=HistGradientBoostingRegressor(loss="poisson",max_iter=90,learning_rate=.06,max_leaf_nodes=15,min_samples_leaf=80,l2_regularization=10.,early_stopping=False,random_state=42)
        m.fit(h[FEATURES],y,sample_weight=sw)
    return m.predict(q[FEATURES])

def evaluate(z,s,out):
    rows=[]
    z=z.copy();z["refit_week"]=((z.week-1)//4)*4+1
    for (yr,wk),q in z.loc[z.season.ge(2019)].groupby(["season","refit_week"],sort=True):
        start=time.perf_counter();ids=set(release_history(s,yr,wk))
        if ids&set(q.game_id):raise ValueError("Future leakage")
        h=z.loc[z.game_id.isin(ids)]
        for market in MARKETS:
            a=h.loc[h.metric.eq(market)];b=q.loc[q.metric.eq(market)].copy()
            if len(a)<300 or b.empty:raise ValueError("Missing market history")
            baseline=b[BASE[market]].to_numpy(float)
            candidates={name:b[name].to_numpy(float) for name in MODELS}
            candidates["recent_blend"]=.75*b.last_game.to_numpy()+.25*b.decay2.to_numpy()
            for kind in ("poisson","boost"):
                raw=fit_predict(a,b,kind)
                w=normalize(b,raw);fixed=preserve_reserve(b,raw)
                candidates[kind]=w;candidates[kind+"_fixed_reserve"]=fixed
                candidates[kind+"_blend"]=.5*baseline+.5*fixed
            for name,v in candidates.items():
                c=b[KEY+["season","week","actual","actual_total","team_total_pred","unseen","zero_usage"]].copy()
                c["model"]=name;c["share"]=v;c["pred"]=v*c.team_total_pred;c["oracle"]=v*c.actual_total
                np.testing.assert_allclose(c.groupby(GROUP).share.sum(),1.,atol=1e-8)
                np.testing.assert_allclose(c.groupby(GROUP).pred.sum(),c.groupby(GROUP).team_total_pred.first(),atol=1e-8)
                rows.append(c)
        print("ADAPTIVE_USAGE_FOLD",json.dumps(dict(season=int(yr),week=int(wk),games=int(q.game_id.nunique()),seconds=time.perf_counter()-start)),flush=True)
    return pd.concat(rows,ignore_index=True)

def summarize(x):
    rows=[]
    for window,z in (("2019_24",x.loc[x.season.between(2019,2024)]),("2025",x.loc[x.season.eq(2025)]),("2026",x.loc[x.season.eq(2026)])):
        for market,m in z.groupby("metric"):
            m=m.assign(loss=(m.pred-m.actual).abs(),oracle_loss=(m.oracle-m.actual).abs(),ce=-m.actual*np.log(np.maximum(m.share,EPS)))
            group=GROUP+["season","week","model"]
            a=m.groupby(group,as_index=False).agg(loss=("loss","sum"),oracle_loss=("oracle_loss","sum"),ce=("ce","sum"),actual=("actual","sum"))
            base=a.loc[a.model.eq(BASE[market]),GROUP+["loss"]].rename(columns={"loss":"base"})
            for model,g in a.groupby("model"):
                j=g.merge(base,on=GROUP,validate="one_to_one")
                if len(j)!=len(g) or len(j)!=len(base):raise ValueError("Unmatched forecast")
                j["delta"]=j.loss-j.base
                v=j.groupby(["season","week"])["delta"].agg(["sum","size"])
                ix=np.random.default_rng(42).integers(len(v),size=(500,len(v)))
                boot=v["sum"].to_numpy()[ix].sum(1)/v["size"].to_numpy()[ix].sum(1)
                k=m.loc[m.model.eq(model)];known=k.loc[k.unseen.eq(0)]
                rows.append(dict(window=window,metric=market,model=model,n=len(g),team_l1=float(g.loss.mean()),conditional_l1=float(g.oracle_loss.mean()),
                    known_mae=float(known.loss.mean()),cross_entropy=float(g.ce.sum()/max(g.actual.sum(),1)),opportunities=float(g.actual.sum()),
                    unknown_actual_share=float(k.loc[k.unseen.eq(1),"actual"].sum()/max(k.actual.sum(),1)),unknown_pred_share=float(k.loc[k.unseen.eq(1),"pred"].sum()/max(k.pred.sum(),1)),
                    delta=float(j.delta.mean()),ci=np.quantile(boot,[.025,.975]).tolist()))
    return rows

class Tests(unittest.TestCase):
    def test_normalize(self):
        z=pd.DataFrame({"game_id":["g"]*3,"team":["X"]*3,"metric":["targets"]*3,"unseen":[0,0,1],"last6":[.5,.4,.1]})
        np.testing.assert_allclose(normalize(z,[1,2,1]),[.25,.5,.25])
        np.testing.assert_allclose(preserve_reserve(z,[1,2,1]),[.3,.6,.1])
    def test_only_reserve(self):
        z=pd.DataFrame({"game_id":["g"],"team":["X"],"metric":["targets"],"unseen":[1],"last6":[1.]})
        np.testing.assert_allclose(preserve_reserve(z,[.2]),[1.])

def main():
    root=Path("reports");out=root/"adaptive_player_usage";out.mkdir(parents=True,exist_ok=True)
    src=root/"player_usage_research/player_usage_predictions.parquet";sched=root/"feature_family_ablation/retrieved_schedule.parquet"
    z=prepare(pd.read_parquet(src));s=pd.read_parquet(sched);s["kickoff"]=kickoff_utc(s)
    if s.game_id.duplicated().any() or s.kickoff.isna().any():raise ValueError("Invalid schedule")
    tick=time.perf_counter();x=evaluate(z,s,out)
    x.to_parquet(out/"adaptive_predictions.parquet",index=False)
    rows=summarize(x);pd.DataFrame(rows).to_csv(out/"comparisons.csv",index=False)
    report=dict(results=rows,seconds=time.perf_counter()-tick,sha256={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in (src,sched)},
      limitations=["2018 warmup, 2019-2026 matched retrospective test, prior-only four-week refits. Archived predictions derived from prior player boxes. No target actuals in features, no actual participants, no historical injury verification.",
        "Poisson and shallow boosted share regression with event-weighted targets, group normalization, fixed or learned unknown reserve and baseline blends. Conditional allocation using actual totals is diagnostic only. Score models not retrained.",
        "No independent prospective holdout or multiplicity correction; candidate selection remains historical. No player-specific predictions for unknown bucket; no joint usage uncertainty or efficiency/PPR. No simulation reruns or production change."])
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("ADAPTIVE_USAGE_RESULTS",json.dumps(rows),flush=True)
    print("ADAPTIVE_USAGE_RUNTIME",json.dumps({"seconds":report["seconds"],"games":int(x.game_id.nunique())}),flush=True)
if __name__=="__main__":
    import sys
    if "--self-test" in sys.argv:unittest.main(argv=[sys.argv[0]])
    else:main()
