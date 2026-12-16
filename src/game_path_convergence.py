"""10k-path numerical convergence and joint-score CDF calibration.

Uses exact Phase 17 transition engine, pinned sources and prior-only forecasts.
One deterministic stratified game sample; nested completed-path prefixes.
No new scores added to simulated paths; empirical benchmark remains separate.
"""
from pathlib import Path
import json,time,zlib,hashlib,unittest
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp
from chronology_audit import kickoff_utc
from team_play_policy_research import release_history
from free_game_research import bridge,make_pool,simulate,anchor_tilt,grade,scripts,MODEL,SCRIPT
from advanced_game_tournament import distribution,matched_summary
from final_score_research import ot_kernel,validate,FINAL
from long_game_benchmark import KEY,Y

SIZES=(256,1024,4096,10000)
PENALTIES=(.5,2.)
ESS_FLOOR=.5
def cdf_weights(a,b,target_w,penalty,prior=None):
    """Minimize half squared marginal CDF mismatch + penalty*KL(w||prior).
    Dual gradient evaluated by histograms and reverse cumulative sums, no
    dense threshold-by-path matrix. Margin and total are equally weighted.
    """
    a=np.asarray(a,int);b=np.asarray(b,int);target_w=np.asarray(target_w,float)
    target_w=target_w/target_w.sum()
    n=len(a)
    u=np.full(n,1/n) if prior is None else np.asarray(prior,float)/np.sum(prior)
    if penalty<=0 or np.any(u<=0):raise ValueError("Invalid calibration prior")
    am=a[:,0]-a[:,1];bm=b[:,0]-b[:,1];at=a.sum(1);bt=b.sum(1)
    mm=min(am.min(),bm.min());tt=min(at.min(),bt.min())
    m=am-mm;t=at-tt
    nm=int(max(am.max(),bm.max())-mm+1);nt=int(max(at.max(),bt.max())-tt+1)
    target=np.r_[np.cumsum(np.bincount(bm-mm,weights=target_w,minlength=nm)),
                 np.cumsum(np.bincount(bt-tt,weights=target_w,minlength=nt))]
    logu=np.log(u)
    def cdf(w):
        return np.r_[np.cumsum(np.bincount(m,weights=w,minlength=nm)),
                     np.cumsum(np.bincount(t,weights=w,minlength=nt))]
    def log_weights(v):
        # A^T v for threshold indicators 1{score<=threshold}.
        tail_m=np.cumsum(v[:nm][::-1])[::-1];tail_t=np.cumsum(v[nm:][::-1])[::-1]
        return logu-(tail_m[m]+tail_t[t])/penalty
    def prob(v):
        l=log_weights(v);return np.exp(l-logsumexp(l))
    def obj(v):
        l=log_weights(v);norm=logsumexp(l);w=np.exp(l-norm)
        return float(penalty*norm+target@v+.5*(v@v)),target+v-cdf(w)
    opt=minimize(obj,np.zeros(nm+nt),jac=True,method="L-BFGS-B",options={"maxiter":150,"ftol":1e-10,"gtol":1e-7})
    w=prob(opt.x)
    # ESS is relative to actual completed paths, not nominal attempted draws.
    # Interpolate coefficients toward uniform if necessary. This case uses
    # uniform priors in the tournament; keep prior optional for testing.
    damped=0
    if 1/(n*np.square(w).sum())<ESS_FLOOR:
        lo=0.;hi=1.
        if 1/(n*np.square(u).sum())<ESS_FLOOR:raise ValueError("Prior ESS too low")
        for _ in range(25):
            mid=(lo+hi)/2
            if 1/(n*np.square(prob(opt.x*mid)).sum())>=ESS_FLOOR:lo=mid
            else:hi=mid
        w=prob(opt.x*lo);damped=1
    return w,dict(ess=float(1/(n*np.square(w).sum())),damped=damped,success=int(opt.success),
         cdf_error=float(np.square(cdf(w)-target).sum()),cdf_error_raw=float(np.square(cdf(u)-target).sum()))

def stratified(z):
    z=z.copy()
    z["rank"]=[zlib.crc32((str(g)+"|phase18-convergence").encode()) for g in z.game_id]
    # 2 games per week earlier, 4 per week in the recent seasons.
    # Selection depends only on game identifier, season and week.
    z=z.sort_values(["season","week","rank"])
    rank=z.groupby(["season","week"]).cumcount()
    return z.loc[rank<np.where(z.season.ge(2025),4,2)].copy()

def path_metrics(a,w):
    m=a[:,0]-a[:,1];t=a.sum(1)
    result=dict(home_prob=float(w[m>0].sum()),tie_prob=float(w[m==0].sum()),
       away_prob=float(w[m<0].sum()),margin_mean=float(w@m),total_mean=float(w@t))
    for k in (3,7,10,14):result["abs_margin_"+str(k)]=float(w[np.abs(m)==k].sum())
    return result

def evaluate(p,d,o,truth,panel,points,s,open_cols,out):
    g=points.loc[points.model.eq(MODEL)].merge(panel[["game_id"]+FINAL],on="game_id",validate="one_to_one")
    z=g.merge(truth.drop(columns=Y),on="game_id",validate="one_to_one")
    v=truth.merge(panel[["game_id"]+Y],on="game_id",suffixes=("_marks","_panel"),validate="one_to_one")
    for k in Y:
        if not v[k+"_marks"].eq(v[k+"_panel"]).all():raise ValueError("Scoring truth mismatch")
    hist=panel[KEY+Y+FINAL].merge(g[["game_id","ph","pa"]],on="game_id",how="left",validate="one_to_one")
    clubs={k:i for i,k in enumerate(sorted(set(p.team)|set(p.opponent_team)))}
    z=stratified(z.loc[z.season.ge(2017)])
    z["refit_week"]=((z.week-1)//4)*4+1
    z[["game_id","season","week"]].to_csv(out/"sampled_games.csv",index=False)
    regs=[];finals=[];script=[];cover=[];numerical=[]
    for (yr,wk),q in z.groupby(["season","refit_week"],sort=True):
        tick=time.perf_counter();ids=set(release_history(s,yr,wk))
        if ids&set(q.game_id):raise ValueError("Leakage")
        opens=o.loc[o.game_id.isin(ids),[f"{k}_{h}" for k in open_cols for h in (1,2)]].to_numpy(float).reshape(-1,len(open_cols),2)
        if not len(opens):raise ValueError("Missing opener history")
        snap,sa=make_pool(p.loc[p.game_id.isin(ids)],clubs,"snap")
        analog,da=make_pool(d.loc[d.game_id.isin(ids)],clubs,"drive")
        earlier=g.loc[g.season.between(yr-3,yr-1)]
        if len(earlier)<250:raise ValueError("Insufficient anchor history")
        rr=[];ff=[];ss=[];cc=[];nn=[]
        for r in q.itertuples(index=False):
            emp,ew=distribution(r,earlier,True)
            inc,pr=ot_kernel(hist,yr,r.ph-r.pa,"era_local")
            draws=[]
            for label,kind,pool,a in (("snap","snap",snap,sa),("drive","drive",analog,da)):
                start=time.perf_counter()
                sc,h,t,diag=simulate(r,opens,pool,a,clubs,kind,1,n=max(SIZES))
                diag["seconds"]=time.perf_counter()-start
                cc.append(dict(game_id=r.game_id,season=int(yr),week=int(r.week),engine=label,**diag))
                draws.append((label,sc,h,t,diag))
            matched=all(len(a[1])>=.95*max(SIZES) for a in draws)
            for c in cc[-2:]:c["matched"]=int(matched)
            if not matched:continue
            reg,final=grade(r,emp,ew,inc,pr,"empirical");rr.append(reg);ff.append(final)
            for label,sc,h,t,diag in draws:
                # Independent deterministic shuffling of completed paths to
                # avoid ordering artifacts; all prefixes remain nested.
                rng=np.random.default_rng(zlib.crc32((r.game_id+"|prefix|"+label).encode()))
                order=rng.permutation(len(sc));sc,h,t=sc[order],h[order],t[order]
                for size in SIZES:
                    count=min(size,len(sc));a,b,c=sc[:count],h[:count],t[:count]
                    w=np.full(count,1/count);aw,ad=anchor_tilt(a,[r.ph,r.pa])
                    variants=[("raw",w,dict(ess=1.,damped=0,success=1,anchor_error=float(np.linalg.norm(w@a-[r.ph,r.pa])))),
                              ("mean",aw,ad)]
                    for lam in PENALTIES:
                        cw,cd=cdf_weights(a,emp,ew,lam)
                        cd["anchor_error"]=float(np.linalg.norm(cw@a-[r.ph,r.pa]))
                        variants.append(("cdf_"+str(lam),cw,cd))
                    for mode,weight,info in variants:
                        name=f"{label}_{mode}_{size}"
                        reg,final=grade(r,a,weight,inc,pr,name);rr.append(reg);ff.append(final)
                        ss.append(scripts(r,a,b,c,weight,name,{**diag,**info,"actual_paths":count}))
                        nn.append(dict(game_id=r.game_id,season=int(yr),week=int(r.week),engine=label,mode=mode,size=size,paths=count,
                            ess=info["ess"],**path_metrics(a,weight)))
        for name,buf,coll in (("reg",rr,regs),("final",ff,finals),("script",ss,script),("coverage",cc,cover),("numeric",nn,numerical)):
            frame=pd.DataFrame(buf);coll.append(frame);frame.to_parquet(out/f"{name}_{yr}_{wk:02d}.parquet",index=False)
        print("PATH_CONVERGENCE_FOLD",json.dumps(dict(season=int(yr),week=int(wk),games=len(q),matched=int(sum(x["matched"] for x in cc)//2),seconds=time.perf_counter()-tick)),flush=True)
    return tuple(pd.concat(x,ignore_index=True) for x in (regs,finals,script,cover,numerical))

def summarize_numeric(x):
    rows=[]
    for (engine,mode),g in x.groupby(["engine","mode"]):
        ref=g.loc[g["size"].eq(max(SIZES))]
        for size,a in g.groupby("size"):
            j=a.merge(ref,on="game_id",suffixes=("","_ref"),validate="one_to_one")
            if len(j)!=len(ref):raise ValueError("Unmatched prefix")
            row=dict(engine=engine,mode=mode,size=int(size),games=len(j),mean_paths=float(j.paths.mean()),ess=float(j.ess.mean()))
            for k in ("home_prob","away_prob","tie_prob","margin_mean","total_mean","abs_margin_3","abs_margin_7"):
                row[k+"_mae"]=float((j[k]-j[k+"_ref"]).abs().mean())
            rows.append(row)
    return rows

class Tests(unittest.TestCase):
    def test_cdf(self):
        a=np.array([[0,0],[7,3],[14,7],[21,14],[28,21]])
        b=np.array([[14,7],[21,14],[28,21]])
        w,d=cdf_weights(a,b,[.2,.4,.4],.5)
        self.assertAlmostEqual(w.sum(),1);self.assertGreaterEqual(d["ess"],.5-1e-7)
        self.assertLess(d["cdf_error"],d["cdf_error_raw"])
        self.assertGreater(w@a[:,0],a[:,0].mean())
    def test_identical(self):
        a=np.array([[0,0],[7,7],[14,7]])
        w,d=cdf_weights(a,a,np.ones(3)/3,2.)
        np.testing.assert_allclose(w,np.ones(3)/3);self.assertAlmostEqual(d["cdf_error"],0.)
    def test_degenerate(self):
        a=np.tile([0,0],(20,1));w,d=cdf_weights(a,np.array([[21,7]]),[1.],.5)
        np.testing.assert_allclose(w,1/20);self.assertGreater(d["cdf_error"],0.)

def main():
    root=Path("reports");out=root/"game_path_convergence";out.mkdir(parents=True,exist_ok=True)
    src=root/"drive_transition_research"
    files=[src/"joint_snap_transitions.parquet",src/"observed_drive_intervals.parquet",src/"prestart_scoring.csv",root/"feature_family_ablation/retrieved_schedule.parquet",root/"long_game_benchmark/panel.parquet",root/"recency_research/point_forecasts.parquet"]
    p,d=pd.read_parquet(files[0]),pd.read_parquet(files[1]);pre=pd.read_csv(files[2]);s,panel,points=[pd.read_parquet(f) for f in files[3:]]
    s["kickoff"]=kickoff_utc(s);validate(panel)
    p,d,o,truth,cols,audit=bridge(p,d,s,pre)
    reg,final,script,cov,num=evaluate(p,d,o,truth,panel,points,s,cols,out)
    for name,v in (("regulation_scores",reg),("final_scores",final),("scripts",script),("coverage",cov),("numerical",num)):
        v.to_parquet(out/(name+".parquet"),index=False)
    # Existing matched_summary requires >=50 games per window; this sample
    # deliberately includes 4 games/week in recent seasons (>=50 if covered).
    rr=matched_summary(reg,"empirical");ff=matched_summary(final,"empirical");nr=summarize_numeric(num)
    ss=[];cc=[]
    for name,g in script.groupby("model"):
        row=dict(model=name,games=len(g),ess=float(g.ess.mean()),min_ess=float(g.ess.min()),anchor_error=float(g.anchor_error.mean()),optimizer_success=float(g.success.mean()))
        for side in ("home","away"):
            for k in SCRIPT:
                col=side+"_"+k;row[col+"_mae"]=float((g[col+"_pred"]-g[col+"_actual"]).abs().mean())
        ss.append(row)
    for name,g in cov.groupby("engine"):
        cc.append(dict(engine=name,games=len(g),matched=int(g.matched.sum()),mean_valid=float(g.paths.mean()),invalid=float(g.invalid.mean()),seconds=float(g.seconds.sum())))
    pd.DataFrame(nr).to_csv(out/"numerical_convergence.csv",index=False)
    report=dict(source=audit,regulation=rr,final=ff,convergence=nr,scripts=ss,coverage=cc,
      sha256={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
      limitations=["Deterministic stratified subset, two games/week 2017-24, four 2025-26; no new independent prospective holdout. 10000 attempted paths per engine/game, report valid counts, nested prefixes of completed paths, not independent replications.",
       "Empirical marginal CDF matching with KL regularization and ESS floor, no path mutation or extra support. Preserves simulated regulation scores and script statistics, but not necessarily calibrated joint distribution. Penalties fixed candidates, not tuned on heldout results.",
       "Phase17 empirical terminal/bridge limitations remain. Common OT extension does not simulate OT scripts. No player attribution or production change. Numerical convergence relative to 10000 completed-path sample is not truth or proof of predictive superiority."])
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    for k,v in (("REG",rr),("FINAL",ff),("NUMERIC",nr),("SCRIPTS",ss),("COVERAGE",cc)):print("PATH_CONVERGENCE_"+k,json.dumps(v),flush=True)
if __name__=="__main__":
    import sys
    if "--self-test" in sys.argv:unittest.main(argv=[sys.argv[0]])
    else:main()
