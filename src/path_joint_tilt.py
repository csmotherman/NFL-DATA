"""Coherent shared-path calibration vs standalone marginal forecasts.
No modification of any simulated score, play, or player statistic.
"""
from pathlib import Path
import json,time,hashlib,unittest,zlib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp
from chronology_audit import kickoff_utc
from team_play_policy_research import release_history
from free_game_research import bridge,make_pool,simulate,anchor_tilt
from conserved_player_counts import prepare,team_setup
from paired_yards_research import setup_rates
from path_actor_pilot import link,weighted_crps,N,IDX,CORE
from path_role_research import weighted_bounds
from path_full_ppr import TurnoverObserver,point_panel,prior_remaining,KEY

MODELS={"unchanged":None,"tilt_1":1.,"tilt_025":.25}
def ess(w):return float(1/(len(w)*np.square(w).sum()))
def tilt(x,target,prior,penalty):
    # Soft moment matching with KL penalty to original score-weighted law.
    # Work in centered scaled features to avoid large irrelevant offsets.
    u=np.asarray(prior,float);u=u/u.sum()
    if (u<=0).any() or ess(u)<.5-1e-7:raise ValueError("Invalid score prior")
    x=np.asarray(x,float);target=np.asarray(target,float)
    center=u@x;x=x-center;target=target-center
    logu=np.log(u)
    def prob(b):
        z=logu+x@b
        return np.exp(z-logsumexp(z))
    def obj(b):
        z=logu+x@b;l=logsumexp(z);w=np.exp(z-l)
        return float(l-target@b+.5*penalty*(b@b)),x.T@w-target+penalty*b
    fit=minimize(obj,np.zeros(x.shape[1]),jac=True,method="L-BFGS-B",options={"maxiter":100,"ftol":1e-10})
    w=prob(fit.x);damped=0
    if ess(w)<.5:
        lo=0.;hi=1.
        for _ in range(30):
            mid=(lo+hi)/2
            if ess(prob(fit.x*mid))>=.5-1e-8:lo=mid
            else:hi=mid
        w=prob(fit.x*lo);damped=1
    if ess(w)<.5-1e-7 or not np.isclose(w.sum(),1):raise ValueError("Calibration ESS")
    return w,dict(ess=ess(w),damped=damped,success=int(fit.success))

def evaluate(p,d,opens,truth,cols,s,a,rates,ppr,points,box):
    # 2 deterministic games/week; sample before any actual performance filter.
    g=points.loc[points.model.eq("rich_half3"),["game_id","ph","pa"]].merge(s[["game_id","season","week","home_team","away_team"]],on="game_id",validate="one_to_one")
    g=g.loc[g.season.ge(2020)&g.game_id.isin(a.game_id)&g.game_id.isin(truth.game_id)].copy()
    g["sample"]=[zlib.crc32((str(x)+"|actor-pilot-v1").encode()) for x in g.game_id]
    g=g.sort_values("sample").groupby(["season","week"],sort=False).head(2)
    g["fold"]=((g.week-1)//4)*4+1
    clubs={k:i for i,k in enumerate(sorted(set(p.team)|set(p.opponent_team)))}
    groups={k:team_setup(v) for k,v in a.groupby(["game_id","side"],sort=False)}
    rg={k:v for k,v in rates.groupby(["game_id","team"],sort=False)}
    # No full-game outcome comparison for OT; exact historical reg box
    # cohort derived from schedule's official overtime indicator.
    has_ot="overtime" in s.columns
    ot=s.set_index("game_id").overtime if has_ot else pd.Series(dtype=float)
    scoretruth=truth.set_index("game_id")
    # Phase27's core actual and core point forecast are scoring-only inputs.
    pp=point_panel(ppr)
    pg={k:v for k,v in pp.groupby(["game_id","team"],sort=False)}
    audits=[];grades=[];teams=[]
    for (yr,wk),q in g.groupby(["season","fold"],sort=True):
        ids=set(release_history(s,yr,wk))
        if ids&set(q.game_id):raise ValueError("Future exposure")
        train=p.loc[p.game_id.isin(ids)]
        o=opens.loc[opens.game_id.isin(ids),[f"{k}_{h}" for k in cols for h in (1,2)]].to_numpy(float).reshape(-1,len(cols),2)
        pool,vals=make_pool(train,clubs,"snap")
        donor=train.loc[~train.bridge_bad]
        if len(donor)!=len(vals):raise ValueError("Donor index alignment")
        for r in q.itertuples(index=False):
            m=[groups[(r.game_id,k)] for k in ("home","away")]
            rates2=[rg[(r.game_id,k)] for k in (r.home_team,r.away_team)]
            observer=TurnoverObserver(donor,m,rates2,zlib.crc32((r.game_id+"|actors").encode()),model="path_share")
            sc,h,t,di=simulate(r,o,pool,vals,clubs,"snap",1,n=N,observer=observer)
            valid=len(sc)>=.95*N
            diag=observer.diag.sum(axis=(0,1))
            # Report mismatches instead of hiding the empirical terminal
            # geometry approximation or dropping incompatible actual rows.
            td=observer.team_stats[:,:,IDX["passing_tds"]]+observer.team_stats[:,:,IDX["rushing_tds"]]
            over=(6*td>sc).sum()
            audits.append(dict(game_id=r.game_id,season=int(yr),week=int(r.week),paths=len(sc),matched=bool(valid),
                **{k:int(v) for k,v in zip(["unknown_scrimmage","unassigned_target","unsupported_off_td","td_score_contradiction","td_geometry_mismatch","missing_yard_mark","lost_fumble"],diag)},
                team_paths=int(2*len(sc)),td_points_exceed_score=int(over),model="path_share",assigned_fumbles=int(sum(f.sum() for f in observer.lost)),unsupported_fumbles=int(observer.diag[:,:,6].sum()-sum(f.sum() for f in observer.lost)),corrected_td_yards=int(observer.corrected.sum()),
                other_boundary=int(observer.other_boundary.sum()),gate_rejections=int(observer.gate_rejections),score_own_td_credit=int(td.sum()),**{k:v for k,v in di.items() if k!="paths"}))
            if not valid:continue
            w,cal=anchor_tilt(sc,[r.ph,r.pa])
            y=scoretruth.loc[r.game_id,["home_points","away_points"]].to_numpy(float)
            blocks=[]
            for side in (0,1):
                team=(r.home_team,r.away_team)[side]
                if (r.game_id,team) not in pg:raise ValueError("Missing player anchor")
                v=pg[(r.game_id,team)].copy()
                lookup={p:j for j,p in enumerate(observer.players[side])}
                if not v.player_id.isin(lookup).all():raise ValueError("PPR candidate mismatch")
                ix=v.player_id.map(lookup).to_numpy(int)
                core=observer.arr[side][:,ix]@CORE
                ints=observer.arr[side][:,ix,IDX["passing_interceptions"]]
                lost=observer.lost[side][:,ix]
                rem=prior_remaining(box,s,r.season,r.week,team,v.player_id)
                rem=np.where(v.out_flag.to_numpy(bool),0.,rem)
                full=core-2.*ints-2.*lost+rem[None,:]
                blocks.append((v,full))
            v=pd.concat([b[0] for b in blocks],ignore_index=True)
            full=np.column_stack([b[1] for b in blocks])
            eligible=v.active_prior.to_numpy(bool)&~v.out_flag.to_numpy(bool)
            mu=v.component.to_numpy(float)
            target=.5*(w@full+mu)
            score_target=w@sc
            # Standardize each active player's error by prior anchor magnitude,
            # not by observed target-game fantasy outcomes.
            scales=np.maximum(5.,.5*np.abs(mu[eligible]))
            features=np.column_stack([sc/7.,full[:,eligible]/scales])
            wanted=np.r_[score_target/7.,target[eligible]/scales]
            for model,penalty in MODELS.items():
                if penalty is None:weight=w;info={"ess":ess(w),"damped":0,"success":1}
                else:weight,info=tilt(features,wanted,w,penalty)
                center=weight@full
                score=weight@sc
                teams.append(dict(game_id=r.game_id,season=int(yr),week=int(r.week),model=model,
                   home_actual=float(y[0]),away_actual=float(y[1]),home_pred=float(score[0]),away_pred=float(score[1]),
                   ess=info["ess"],damped=info["damped"],success=info["success"],
                   target_error=float(np.abs(center[eligible]-target[eligible]).mean()) if eligible.any() else 0.,
                   score_shift=float(np.abs(score-score_target).mean()),
                   score_crps=float(weighted_crps(sc,weight,y).mean()),
                   win_brier=float(np.square(np.array([weight[sc[:,0]>sc[:,1]].sum(),weight[sc[:,0]==sc[:,1]].sum(),weight[sc[:,0]<sc[:,1]].sum()])-np.array([y[0]>y[1],y[0]==y[1],y[0]<y[1]])).sum())))
                if not has_ot or pd.isna(ot.get(r.game_id,np.nan)) or float(ot[r.game_id])!=0:continue
                actual=v.actual.to_numpy(float)
                lo,hi=weighted_bounds(full,weight);crps=weighted_crps(full,weight,actual)
                for j,z in enumerate(v.itertuples(index=False)):
                    grades.append(dict(game_id=r.game_id,team=z.team,player_id=z.player_id,season=int(yr),week=int(r.week),position=z.prior_pos,
                      active=bool(z.active_prior),actual=float(actual[j]),pred=float(center[j]),component=float(z.component),point_blend=float(z.point_blend),model=model,
                      crps=float(crps[j]),p10=float(lo[j]),p90=float(hi[j]),covered=bool(lo[j]<=actual[j]<=hi[j]),
                      prob10=float(weight[full[:,j]>=10].sum()),prob20=float(weight[full[:,j]>=20].sum())))
        print("JOINT_TILT_FOLD",json.dumps(dict(season=int(yr),week=int(wk),games=len(q))),flush=True)
    return pd.DataFrame(audits),pd.DataFrame(grades),pd.DataFrame(teams),has_ot

def matched_scores(x,marginal,old):
    # Compare matched archived standalone distributions and exact replay.
    base=old.loc[old.model.eq("explicit_turnovers"),KEY+["actual","pred","crps"]]
    j=x.loc[x.model.eq("unchanged")].merge(base,on=KEY,suffixes=("","_old"),validate="one_to_one")
    if len(j)!=len(base):raise ValueError("Replay coverage mismatch")
    for k in ("actual","pred","crps"):np.testing.assert_allclose(j[k],j[k+"_old"],atol=1e-8)
    b=marginal.loc[marginal.anchor.eq("blend75")&marginal.model.eq("empirical_local")].copy()
    b=b[KEY+["actual","mean","crps","cover80","width80","prob10","prob20"]].rename(columns={k:"marginal_"+k for k in ["actual","mean","crps","cover80","width80","prob10","prob20"]})
    z=x.merge(b,on=KEY,validate="many_to_one")
    if len(z)!=len(x):raise ValueError("Marginal benchmark coverage mismatch")
    np.testing.assert_allclose(z.actual,z.marginal_actual)
    rows=[]
    for window,v in (("all",z),("2020_24",z.loc[z.season.between(2020,2024)]),("2025",z.loc[z.season.eq(2025)]),("2026",z.loc[z.season.eq(2026)])):
        for segment,g in (("all",v),("prior5",v.loc[v.active])):
            for (model,role),q in pd.concat([g,g.assign(position="ALL")]).groupby(["model","position"]):
                delta=q.crps-q.marginal_crps
                c=q.assign(delta=delta).groupby(["season","week"]).delta.agg(["sum","size"])
                ix=np.random.default_rng(42).integers(len(c),size=(500,len(c)))
                boot=c["sum"].to_numpy()[ix].sum(1)/c["size"].to_numpy()[ix].sum(1)
                rows.append(dict(window=window,segment=segment,model=model,position=role,n=len(q),
                    mae=float((q.pred-q.actual).abs().mean()),component_mae=float((q.component-q.actual).abs().mean()),
                    crps=float(q.crps.mean()),marginal_crps=float(q.marginal_crps.mean()),marginal_mae=float((q.marginal_mean-q.actual).abs().mean()),
                    coverage80=float(q.covered.mean()),marginal_cover80=float(q.marginal_cover80.mean()),
                    width80=float((q.p90-q.p10).mean()),marginal_width80=float(q.marginal_width80.mean()),
                    brier10=float(((q.prob10-q.actual.ge(10))**2).mean()),marginal_brier10=float(((q.marginal_prob10-q.actual.ge(10))**2).mean()),
                    brier20=float(((q.prob20-q.actual.ge(20))**2).mean()),marginal_brier20=float(((q.marginal_prob20-q.actual.ge(20))**2).mean()),
                    delta=float(delta.mean()),ci=np.quantile(boot,[.025,.975]).tolist()))
    return rows

class Tests(unittest.TestCase):
    def test_tilt(self):
        x=np.array([[0.,0.],[1.,1.],[2.,0.],[3.,1.]])
        u=np.full(4,.25);w,d=tilt(x,np.array([2.5,.5]),u,.25)
        self.assertGreater(w@x[:,0],u@x[:,0])
        self.assertGreaterEqual(d["ess"],.5-1e-7)
        np.testing.assert_allclose(w.sum(),1.)
    def test_unchanged(self):
        x=np.array([[0.,1.],[1.,3.]])
        u=np.array([.4,.6]);w,_=tilt(x,u@x,u,1.)
        np.testing.assert_allclose(w,u)

def main():
    root=Path("reports");out=root/"path_joint_tilt";out.mkdir(parents=True,exist_ok=True)
    drive=root/"drive_transition_research";old=root/"path_actor_pilot";full=root/"path_full_ppr"
    paths=[drive/"joint_snap_transitions.parquet",drive/"observed_drive_intervals.parquet",drive/"prestart_scoring.csv",
      root/"play_outcome_research/observed_outcome_transitions.parquet",root/"feature_family_ablation/retrieved_schedule.parquet",
      root/"availability_audit/availability_predictions.parquet",root/"touchdown_research/touchdown_predictions.parquet",
      root/"positional_efficiency/player_efficiency_predictions.parquet",root/"ppr_research/ppr_predictions.parquet",root/"recency_research/point_forecasts.parquet",
      old/"retrieved_receiver_marks.parquet",full/"player_scores.parquet",full/"path_audit.csv",root/"ppr_research/ppr_source.parquet",
      full/"retrieved_scoring_marks.parquet",root/"ppr_distribution/distribution_predictions.parquet"]
    p,d=pd.read_parquet(paths[0]),pd.read_parquet(paths[1]);pre=pd.read_csv(paths[2])
    raw,s,u,t,e,pp,points,receiver,base=[pd.read_parquet(f) for f in paths[3:12]]
    old_audit=pd.read_csv(paths[12]);box,marks,marginal=[pd.read_parquet(f) for f in paths[13:]]
    box=box.merge(marks,on=KEY,validate="one_to_one")
    if len(box)!=len(marks):raise ValueError("Pinned scoring marks mismatch")
    s["kickoff"]=kickoff_utc(s)
    raw=raw.merge(receiver,on=["game_id","play_id"],how="left",indicator=True,validate="one_to_one",sort=False)
    if not raw._merge.eq("both").all():raise ValueError("Missing pinned receiver mark")
    p=link(p,raw.drop(columns="_merge"));p,d,o,truth,cols,source=bridge(p,d,s,pre)
    a,_=prepare(u,t,s);rates=setup_rates(e);tick=time.perf_counter()
    c,x,v,_=evaluate(p,d,o,truth,cols,s,a,rates,pp,points,box)
    j=c.merge(old_audit,on="game_id",suffixes=("","_old"),validate="one_to_one")
    if len(j)!=len(old_audit) or len(j)!=len(c):raise ValueError("Game coverage mismatch")
    for k in ("paths","matched","gate_rejections","td_geometry_mismatch","td_points_exceed_score","assigned_fumbles"):
        np.testing.assert_array_equal(j[k],j[k+"_old"])
    rows=matched_scores(x,marginal,base)
    score=[]
    for model,g in v.groupby("model"):
        score.append(dict(model=model,games=len(g),score_mae=float((np.abs(g.home_pred-g.home_actual)+np.abs(g.away_pred-g.away_actual)).mean()/2),
          score_crps=float(g.score_crps.mean()),win_brier=float(g.win_brier.mean()),ess=float(g.ess.mean()),min_ess=float(g.ess.min()),damped=int(g.damped.sum()),success=int(g.success.sum()),
          score_shift=float(g.score_shift.mean()),target_error=float(g.target_error.mean())))
    c.to_csv(out/"path_audit.csv",index=False);x.to_parquet(out/"player_scores.parquet",index=False);v.to_parquet(out/"game_scores.parquet",index=False);pd.DataFrame(rows).to_csv(out/"comparisons.csv",index=False)
    report=dict(source=source,results=rows,score=score,seconds=time.perf_counter()-tick,sha256={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in paths},
      limitations=["Phase35 replay, fixed 242-game pilot, 256 attempted regulation paths/game. Same support, all simulated stats untouched. Common game-level path probability for all players and scores. Targets half way toward archived component means for pregame active players and original score means; two predeclared KL penalties and ESS floor50%. No target outcomes in reweighting.",
      "Comparison to pinned Phase28 blend75 empirical_local marginal forecasts on exact non-OT candidate cohort; marginal model is not joint. Score comparisons regulation only. No OT attribution, full fumble identity or prospective holdout. No production change."])
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("JOINT_TILT_RESULTS",json.dumps([r for r in rows if r["segment"]=="prior5" and (r["position"]=="ALL" or r["window"]=="all")]),flush=True)
    print("JOINT_TILT_SCORE",json.dumps(score),flush=True);print("JOINT_TILT_RUNTIME",json.dumps({"seconds":report["seconds"]}),flush=True)
if __name__=="__main__":
    import sys
    if "--self-test" in sys.argv:unittest.main(argv=[sys.argv[0]])
    else:main()
