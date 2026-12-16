"""Prior-only full-path drive calibration on Phase 15's exact draws.
Reweight intact observed joint-transition paths; no artificial points, snaps,
elapsed seconds or independent marginal resampling. Conditional drive research.
"""
from pathlib import Path
import json,time,unittest,hashlib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge
from chronology_audit import kickoff_utc
from team_play_policy_research import release_history
from drive_transition_research import N,DONOR,OUT,choose_starts
from clock_feasible_drive import ClockPools,feasible_snap,urgency

METRICS=["own","gap","snaps"]
SCALE=np.array([3.,120.,5.])
KEY=["game_id","block"]
VARIANTS=["raw","global_score","state_score","team_score","state_joint","team_joint"]
ESS_FLOOR=.5
NUM=["down","ydstogo","yardline_100","score_differential","half_seconds_remaining","posteam_timeouts_remaining","defteam_timeouts_remaining","margin_urgency","clock_log"]
CAT=["half","urgency","down_zone","time_margin"]
def features(p):
    z=p.copy()
    z["urgency"]=[urgency(r) for r in z.itertuples(index=False)]
    z["margin_urgency"]=z.score_differential*(1-z.half_seconds_remaining/1800.)
    z["clock_log"]=np.log1p(z.half_seconds_remaining)
    z["down_zone"]=z.down.astype(str)+":"+np.digitize(z.yardline_100,[11,21,51,81]).astype(str)
    z["time_margin"]=z.half.astype(str)+":"+np.digitize(z.half_seconds_remaining,[31,121,301,901]).astype(str)+":"+np.digitize(z.score_differential,[-14,-7,0,1,8,15]).astype(str)
    return z

def train_offsets(h,q,team=False):
    cols=CAT+(["team","opponent_team"] if team else [])
    pre=ColumnTransformer([("numeric",StandardScaler(),NUM),("categorical",OneHotEncoder(handle_unknown="ignore"),cols)])
    model=make_pipeline(pre,Ridge(alpha=100.,solver="lsqr",tol=1e-7))
    residual=h[[k+"_actual" for k in METRICS]].to_numpy()-h[[k+"_pred" for k in METRICS]].to_numpy()
    model.fit(h,residual/SCALE)
    return model.predict(q)*SCALE

def probabilities(z,coef):
    log=z@coef;log-=log.max()
    w=np.exp(log);return w/w.sum()

def tilt(x,target,cols,ess_floor=ESS_FLOOR):
    """Maximum entropy relative to equal path weights with moment targets.
    A weak dual penalty makes unreachable/degenerate constraints well-defined.
    If ESS falls below floor, damp toward uniform, retaining every original path.
    """
    n=len(x);uniform=np.full(n,1/n)
    y=x[:,cols]/SCALE[[METRICS.index(OUT[c]) for c in cols]]
    scale=SCALE[[METRICS.index(OUT[c]) for c in cols]]
    target=np.asarray(target,float)/scale
    # Center around raw expectation for numerical conditioning.
    center=y.mean(axis=0);z=y-center;t=target-center
    def obj(a):
        v=z@a;top=v.max();w=np.exp(v-top);total=w.sum();w/=total
        return float(top+np.log(total/n)-t@a+.0025*(a@a)),z.T@w-t+.005*a
    fit=minimize(obj,np.zeros(len(cols)),jac=True,method="L-BFGS-B",bounds=[(-10,10)]*len(cols),options={"maxiter":60,"ftol":1e-11,"gtol":1e-7})
    coef=fit.x
    if not np.isfinite(coef).all():
        return uniform,dict(ess=1.,damped=0,success=0,requested_error=float(np.linalg.norm(center-target)))
    w=probabilities(z,coef);ess=1/(n*np.square(w).sum());damped=0
    if ess<ess_floor:
        lo=0.;hi=1.
        for _ in range(25):
            mid=(lo+hi)/2
            a=probabilities(z,coef*mid)
            if 1/(n*np.square(a).sum())>=ess_floor:lo=mid
            else:hi=mid
        w=probabilities(z,coef*lo);damped=1
    return w,dict(ess=float(1/(n*np.square(w).sum())),damped=damped,success=int(fit.success),
                  requested_error=float(np.linalg.norm(w@y-target)))

def weighted_crps(a,w,y):
    order=np.argsort(a);x=np.asarray(a)[order];p=np.asarray(w)[order]
    # E|X-y| - 1/2 E|X-X'|. Exact weighted support, including duplicate paths.
    return float(p@np.abs(x-y)-np.sum(p*x*(2*np.cumsum(p)-p-1)))

def metric_row(r,x,w,label,diag):
    a=np.array([getattr(r,k) for k in OUT],float)
    row=dict(game_id=r.game_id,block=int(r.block),season=int(r.season),week=int(r.week),team=r.team,
        urgency=urgency(r),model=label,paths=len(x),**diag)
    for i,k in enumerate(OUT):
        row[k+"_actual"]=a[i];row[k+"_pred"]=float(w@x[:,i]);row[k+"_crps"]=weighted_crps(x[:,i],w,a[i])
    row["score_brier"]=float((w@(x[:,0]>0)-(a[0]>0))**2)
    return row

def evaluate(p,d,archived,s,out):
    clubs={v:i for i,v in enumerate(sorted(set(p.team)|set(p.opponent_team)))}
    starts=features(choose_starts(d.loc[d.season.ge(2017)]))
    starts["refit_week"]=((starts.week-1)//4)*4+1
    past=archived.loc[archived.model.eq("feasible_team")&archived.eligible.eq(1)].copy()
    # Archived predictions are themselves strictly prior-only; merge only
    # observed pre-drive state, not realized drive facts into fit features.
    pre=KEY+NUM+CAT+["team","opponent_team"]
    hist=past.drop(columns=["team","urgency"]).merge(starts[pre],on=KEY,validate="one_to_one")
    archive=past.set_index(KEY)
    frames=[];skipped=[]
    for (yr,wk),q in starts.loc[starts.season.ge(2018)].groupby(["season","refit_week"],sort=True):
        tick=time.perf_counter()
        ids=set(release_history(s,yr,wk));h=hist.loc[hist.game_id.isin(ids)].copy()
        if len(h)<300 or ids&set(q.game_id):raise ValueError("Missing prior calibration or leakage")
        z=p.loc[p.game_id.isin(ids)&~p.block_bad]
        pool=ClockPools(z,clubs,"snap");a=z[DONOR].fillna(0).to_numpy(float)
        errors=h[[k+"_actual" for k in METRICS]].to_numpy()-h[[k+"_pred" for k in METRICS]].to_numpy()
        global_delta=errors.mean(axis=0)
        state=train_offsets(h,q,False);team=train_offsets(h,q,True)
        rows=[]
        for i,r in enumerate(q.itertuples(index=False)):
            x,diag=feasible_snap(r,a,pool,clubs,1)
            k=(r.game_id,r.block)
            eligible=k in archive.index
            if eligible!=(len(x)>=.95*N):raise ValueError("Replayed eligibility mismatch")
            if not eligible:
                skipped.append(dict(game_id=r.game_id,block=int(r.block),season=int(yr),week=int(r.week),urgency=urgency(r),paths=len(x)))
                continue
            # Assert that replay matches the pinned historical predictions.
            raw=x.mean(axis=0)
            np.testing.assert_allclose(raw,archive.loc[k,[v+"_pred" for v in OUT]].to_numpy(float),rtol=0,atol=1e-9)
            uniform=np.full(len(x),1/len(x))
            rows.append(metric_row(r,x,uniform,"raw",dict(ess=1.,damped=0,success=1,requested_error=0.)))
            for name,offset,joint in [("global_score",global_delta,False),("state_score",state[i],False),("team_score",team[i],False),("state_joint",state[i],True),("team_joint",team[i],True)]:
                ix=[OUT.index(c) for c in METRICS] if joint else [0]
                target=raw[ix]+offset[:len(ix)]
                # Do not request negative points, beyond-clock elapsed, or
                # impossible moments outside observed support. Report residual
                # error to the requested (unclipped) target.
                w,dg=tilt(x,target,ix)
                rows.append(metric_row(r,x,w,name,dg))
        f=pd.DataFrame(rows);frames.append(f)
        f.to_parquet(out/f"fold_{yr}_{wk:02d}.parquet",index=False)
        print("DRIVE_CALIBRATION_FOLD",json.dumps(dict(season=int(yr),week=int(wk),training=len(h),starts=len(q),scored=len(f)//len(VARIANTS),seconds=time.perf_counter()-tick)),flush=True)
    pd.DataFrame(skipped,columns=KEY+["season","week","urgency","paths"]).to_csv(out/"excluded_starts.csv",index=False)
    return pd.concat(frames,ignore_index=True)

def summarize(x):
    rows=[];pairs=[]
    for window,p in (("2018_24",x.loc[x.season.between(2018,2024)]),("2025",x.loc[x.season.eq(2025)]),("2026",x.loc[x.season.eq(2026)])):
        for seg in ("all","late_leading","late_trailing","late_tied","other"):
            z=p if seg=="all" else p.loc[p.urgency.eq(seg)]
            base=z.loc[z.model.eq("raw"),KEY+["own_crps","gap_crps","snaps_crps"]]
            for name,g in z.groupby("model"):
                row=dict(window=window,segment=seg,model=name,n=len(g),ess=float(g.ess.mean()),min_ess=float(g.ess.min()),damped=float(g.damped.mean()),optimizer_success=float(g.success.mean()),target_error=float(g.requested_error.mean()))
                row.update({k:float(g[k].mean()) for k in g if k.endswith(("_crps","_pred","_actual")) or k=="score_brier"})
                rows.append(row)
                j=g.merge(base,on=KEY,suffixes=("","_base"),validate="one_to_one")
                if len(j)!=len(base) or len(j)!=len(g):raise ValueError("Unmatched calibration")
                for metric in ("own_crps","gap_crps","snaps_crps"):
                    j["delta"]=j[metric]-j[metric+"_base"]
                    v=j.groupby("game_id")["delta"].agg(["sum","size"])
                    ix=np.random.default_rng(42).integers(len(v),size=(500,len(v)))
                    boot=v["sum"].to_numpy()[ix].sum(axis=1)/v["size"].to_numpy()[ix].sum(axis=1)
                    pairs.append(dict(window=window,segment=seg,model=name,metric=metric,n=len(j),delta=float(j.delta.mean()),ci=np.quantile(boot,[.025,.975]).tolist()))
    return rows,pairs

class Tests(unittest.TestCase):
    def test_weighted_crps(self):
        self.assertAlmostEqual(weighted_crps([0,2],[.5,.5],1),.5)
        self.assertAlmostEqual(weighted_crps([0,2],[1,0],1),1.)
    def test_tilt(self):
        x=np.array([[0.,0,10,1],[3.,0,40,2],[7.,0,70,4]])
        w,d=tilt(x,[3.5],[0])
        self.assertAlmostEqual(w.sum(),1)
        self.assertGreater(w@x[:,0],x[:,0].mean())
        self.assertGreaterEqual(d["ess"],ESS_FLOOR-1e-7)
    def test_no_support(self):
        x=np.array([[0.,0,10,1]]*5)
        w,d=tilt(x,[7.],[0])
        np.testing.assert_allclose(w,.2)
        self.assertGreater(d["requested_error"],0)
    def test_joint(self):
        x=np.array([[0.,0,10,1],[3.,0,40,2],[7.,0,70,4]])
        w,d=tilt(x,[4.,45.,3.],[0,2,3])
        self.assertAlmostEqual(w.sum(),1)
        self.assertGreaterEqual(d["ess"],ESS_FLOOR-1e-7)

def main():
    root=Path("reports");out=root/"drive_path_calibration";out.mkdir(parents=True,exist_ok=True)
    src=root/"drive_transition_research"
    files=[src/"joint_snap_transitions.parquet",src/"observed_drive_intervals.parquet",root/"clock_feasible_drive/drive_scores.parquet",root/"feature_family_ablation/retrieved_schedule.parquet"]
    p,d,archived,s=[pd.read_parquet(f) for f in files];s["kickoff"]=kickoff_utc(s)
    if s.kickoff.isna().any() or s.game_id.duplicated().any():raise ValueError("Invalid schedule")
    x=evaluate(p,d,archived,s,out)
    if x.duplicated(KEY+["model"]).any():raise ValueError("Duplicate forecasts")
    x.to_parquet(out/"calibrated_scores.parquet",index=False)
    r,pairs=summarize(x);pd.DataFrame(r).to_csv(out/"comparisons.csv",index=False);pd.DataFrame(pairs).to_csv(out/"paired.csv",index=False)
    report=dict(results=r,paired=pairs,ess_floor=ESS_FLOOR,sha256={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
      limitations=["Conditional sampled historical starts, 2017 OOS warmup, 2018-2026 matched calibration evaluation. Exact Phase 15 team path draws replayed and means checked. No new clock mechanics or game simulator.",
      "Prior-only OOS residuals, four-week frozen releases, previous season and earlier eligible weeks. Global, contextual ridge, team/opponent ridge, score-only and joint score/clock/snap moment candidates. Fixed shrinkage and ESS floor experimental, no pristine holdout.",
      "Exponential path weights preserve each sampled path and its existing limitations; cannot correct unsupported scores or missing legal terminal transitions. Penalized optimization targets approximate, effective sample size audited; no claim of exact anchor matching.",
      "Raw scores use only completed paths for starts meeting >=95% threshold. Path weights are not new simulation draws. Prior archived eligible rows used for fitting. No future results or production change."])
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("DRIVE_CALIBRATION_RESULTS",json.dumps(r),flush=True)
    print("DRIVE_CALIBRATION_PAIRS",json.dumps(pairs),flush=True)
if __name__=="__main__":
    import sys
    if "--self-test" in sys.argv:unittest.main(argv=[sys.argv[0]])
    else:main()
