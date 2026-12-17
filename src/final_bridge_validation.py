"""One predeclared score-CDF calibration challenger on frozen integrated paths."""
from pathlib import Path
import json,time,hashlib,unittest,zlib
import numpy as np
import pandas as pd
from chronology_audit import kickoff_utc
from team_play_policy_research import release_history
from free_game_research import bridge,make_pool,simulate,anchor_tilt
from conserved_player_counts import prepare,team_setup
from paired_yards_research import setup_rates
from path_actor_pilot import link,weighted_crps,IDX,CORE
from path_role_research import weighted_bounds
from path_full_ppr import TurnoverObserver,point_panel,prior_remaining,KEY
from path_joint_tilt import tilt,ess
from advanced_game_tournament import distribution
from final_score_research import validate,compress,extend,ot_kernel,grade_one
from game_path_convergence import cdf_weights
from recent_integrated_validation import paired_ci,summarize

N=4096
SIZES=(N,)

def cdf_calibrate(sc,empirical,ew,w):
    u=np.asarray(w,float);u=u/u.sum()
    # Prior tilt's tolerance permits ESS infinitesimally below .5.
    # Restore strict feasibility without any material weight change.
    if ess(u)<.5:
        if ess(u)<.5-1e-7:raise ValueError("Invalid prior ESS")
        u=(1.-1e-6)*u+1e-6/len(u)
    q,d=cdf_weights(sc,empirical,ew,1.,prior=u)
    if ess(q)<.5-1e-8 or not np.isclose(q.sum(),1):raise ValueError("Invalid final ESS")
    return q,d

def verify_replay(x,v,c,bp,bs,ba):
    for now,old,keys,fields in (
       (x.loc[x.model.eq("integrated")],bp,KEY,["actual","pred","crps","prob10","prob20","p10","p90"]),
       (v.loc[v.model.ne("cdf_hybrid")],bs,["game_id","model","scope"],["score_mae","margin_crps","total_crps","brier"]),
       (c,ba,["game_id"],["paths","td_geometry_mismatch","td_points_exceed_score","assigned_fumbles"])):
        z=now.merge(old,on=keys,validate="one_to_one",suffixes=("","_old"))
        if len(z)!=len(now) or len(z)!=len(old):raise ValueError("Replay coverage mismatch")
        for f in fields:np.testing.assert_allclose(z[f],z[f+"_old"],atol=1e-8)

def evaluate(p,d,opens,truth,cols,s,a,rates,ppr,points,box,out,pilot,panel):
    # 2 deterministic games/week; sample before any actual performance filter.
    g=points.loc[points.model.eq("rich_half3"),["game_id","ph","pa"]].merge(s[["game_id","season","week","home_team","away_team"]],on="game_id",validate="one_to_one")
    g=g.loc[g.season.ge(2020)&g.game_id.isin(a.game_id)&g.game_id.isin(truth.game_id)].copy()
    g["sample"]=[zlib.crc32((str(x)+"|actor-pilot-v1").encode()) for x in g.game_id]
    # Freeze the previously developed model and exclude every Phase32–36 pilot game.
    g=g.loc[g.season.ge(2025)&~g.game_id.isin(pilot)].copy()
    g[["game_id","season","week"]].to_csv(out/"sampled_games.csv",index=False)
    if g.empty:raise ValueError("No nonpilot games")
    history=points.loc[points.model.eq("rich_half3")].copy()
    hist=panel[["game_id","season","home_points","away_points","home_score","away_score"]].merge(history[["game_id","ph","pa"]],on="game_id",how="left",validate="one_to_one")
    final_truth=panel.set_index("game_id")
    check=truth.merge(panel[["game_id","home_points","away_points"]],on="game_id",suffixes=("","_panel"),validate="one_to_one")
    for k in ("home_points","away_points"):
        np.testing.assert_array_equal(check[k],check[k+"_panel"])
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
    audits=[];grades=[];teams=[];joint=[]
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
            tick=time.perf_counter()
            observer=TurnoverObserver(donor,m,rates2,zlib.crc32((r.game_id+"|actors").encode()),n=N,model="path_share")
            sc,h,t,di=simulate(r,o,pool,vals,clubs,"snap",1,n=N,observer=observer)
            runtime=time.perf_counter()-tick
            valid=len(sc)>=.95*N
            diag=observer.diag.sum(axis=(0,1))
            # Report mismatches instead of hiding the empirical terminal
            # geometry approximation or dropping incompatible actual rows.
            td=observer.team_stats[:,:,IDX["passing_tds"]]+observer.team_stats[:,:,IDX["rushing_tds"]]
            over=(6*td>sc).sum()
            audits.append(dict(game_id=r.game_id,season=int(yr),week=int(r.week),paths=len(sc),matched=bool(valid),simulation_seconds=runtime,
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
            # Retain actual valid path indices so prefix budgets refer to
            # attempts, not a silently replaced set of successful paths.
            accepted=np.flatnonzero(observer.keep)
            if len(accepted)!=len(sc):raise ValueError("Path-index mismatch")
            eligible=v.active_prior.to_numpy(bool)&~v.out_flag.to_numpy(bool)
            mu=v.component.to_numpy(float)
            scales=np.maximum(5.,.5*np.abs(mu[eligible]))
            for n in SIZES:
                keep=accepted<n
                if keep.sum()<.95*n:continue
                score_paths=sc[keep];fp=full[keep]
                tick2=time.perf_counter()
                prior,_=anchor_tilt(score_paths,[r.ph,r.pa])
                target=.5*(prior@fp+mu);score_target=prior@score_paths
                features=np.column_stack([score_paths/7.,fp[:,eligible]/scales])
                wanted=np.r_[score_target/7.,target[eligible]/scales]
                weight,info=tilt(features,wanted,prior,.25)
                calibration_seconds=time.perf_counter()-tick2
                center=weight@fp;score=weight@score_paths
                margin=score_paths[:,0]-score_paths[:,1];total=score_paths.sum(1)
                win=weight[margin>0].sum();tie=weight[margin==0].sum()
                # Matched regulation and final score comparison. Apply the same
                # prior-season OT score kernel to both distributions; do not
                # call this an overtime player simulation.
                earlier=history.loc[history.season.between(yr-3,yr-1)]
                empirical,ew=distribution(r,earlier,True)
                inc,ip=ot_kernel(hist,yr,r.ph-r.pa,"era_local")
                final_y=final_truth.loc[r.game_id,["home_score","away_score"]].to_numpy(int)
                # Joint CDF calibration changes only path weights. Keep all
                # original player/score paths and the same OT score kernel.
                hybrid,cd=cdf_calibrate(score_paths,empirical,ew,weight)
                audits[-1].update(ess=float(info["ess"]),cdf_ess=float(cd["ess"]),
                    cdf_error=float(cd["cdf_error"]),cdf_error_raw=float(cd["cdf_error_raw"]),
                    cdf_damped=int(cd["damped"]),cdf_success=int(cd["success"]),
                    calibration_seconds=calibration_seconds)
                for name,paths,pw in (("integrated",score_paths,weight),("cdf_hybrid",score_paths,hybrid),("empirical",empirical,ew)):
                    paths,pw=compress(paths,pw)
                    final,fw=extend(paths,pw,inc,ip)
                    for scope,sp,sw,sy in (("regulation",paths,pw,y),("final",final,fw,final_y)):
                        z=grade_one(sp,sw,*sy)
                        teams.append(dict(game_id=r.game_id,season=int(yr),week=int(r.week),model=name,scope=scope,
                             score_mae=float(np.abs(sw@sp-sy).mean()),**z))
                comparable=bool(has_ot and pd.notna(ot.get(r.game_id,np.nan)) and float(ot[r.game_id])==0)
                actual=v.actual.to_numpy(float)
                for model,pw in (("integrated",weight),("cdf_hybrid",hybrid)):
                    center=pw@fp;lo,hi=weighted_bounds(fp,pw);crps=weighted_crps(fp,pw,actual)
                    if comparable and eligible.any():
                        for side in ("home","away","game"):
                            mask=eligible if side=="game" else eligible&v.team.eq(r.home_team if side=="home" else r.away_team).to_numpy()
                            if not mask.any():continue
                            sums=fp[:,mask].sum(1);ay=float(actual[mask].sum())
                            joint.append(dict(game_id=r.game_id,season=int(yr),week=int(r.week),model=model,scope=side,players=int(mask.sum()),
                                 actual=ay,pred=float(pw@sums),crps=float(weighted_crps(sums[:,None],pw,np.array([ay]))[0])))
                    for j,z in enumerate(v.itertuples(index=False)):
                        grades.append(dict(game_id=r.game_id,team=z.team,player_id=z.player_id,season=int(yr),week=int(r.week),position=z.prior_pos,
                          active=bool(z.active_prior),comparable=comparable,n=n,model=model,actual=float(actual[j]),pred=float(center[j]),component=float(z.component),
                          crps=float(crps[j]),p10=float(lo[j]),p90=float(hi[j]),covered=bool(lo[j]<=actual[j]<=hi[j]),
                          prob10=float(pw[fp[:,j]>=10].sum()),prob20=float(pw[fp[:,j]>=20].sum())))
        print("FINAL_BRIDGE_FOLD",json.dumps(dict(season=int(yr),week=int(wk),games=len(q))),flush=True)
    return pd.DataFrame(audits),pd.DataFrame(grades),pd.DataFrame(teams),pd.DataFrame(joint)




class Tests(unittest.TestCase):
    def test_cdf(self):
        a=np.array([[7,3],[14,7],[21,7],[28,7]])
        b=np.array([[21,7],[28,7]])
        w,d=cdf_calibrate(a,b,np.array([.5,.5]),np.full(4,.25))
        self.assertGreater(w@a[:,0],np.mean(a[:,0]))
        self.assertGreaterEqual(d["ess"],.5-1e-8)
        self.assertLessEqual(d["cdf_error"],d["cdf_error_raw"]+1e-9)

def main():
    root=Path("reports");out=root/"final_bridge_validation";out.mkdir(parents=True,exist_ok=True)
    drive=root/"drive_transition_research";old=root/"path_actor_pilot";full=root/"path_full_ppr"
    paths=[drive/"joint_snap_transitions.parquet",drive/"observed_drive_intervals.parquet",drive/"prestart_scoring.csv",
      root/"play_outcome_research/observed_outcome_transitions.parquet",root/"feature_family_ablation/retrieved_schedule.parquet",
      root/"availability_audit/availability_predictions.parquet",root/"touchdown_research/touchdown_predictions.parquet",
      root/"positional_efficiency/player_efficiency_predictions.parquet",root/"ppr_research/ppr_predictions.parquet",root/"recency_research/point_forecasts.parquet",
      old/"retrieved_receiver_marks.parquet",root/"ppr_research/ppr_source.parquet",full/"retrieved_scoring_marks.parquet",
      old/"path_audit.csv",root/"long_game_benchmark/panel.parquet",root/"ppr_distribution/distribution_predictions.parquet",root/"recent_integrated_validation/player_scores.parquet",root/"recent_integrated_validation/game_scores.parquet",root/"recent_integrated_validation/path_audit.csv"]
    p,d=pd.read_parquet(paths[0]),pd.read_parquet(paths[1]);pre=pd.read_csv(paths[2])
    raw,s,u,t,e,pp,points,receiver,box,marks=[pd.read_parquet(f) for f in paths[3:13]]
    pilot=set(pd.read_csv(paths[13]).game_id);panel,marginal,base_players,base_scores=[pd.read_parquet(f) for f in paths[14:18]]
    base_audit=pd.read_csv(paths[18])
    validate(panel)
    box=box.merge(marks,on=KEY,validate="one_to_one")
    if len(box)!=len(marks):raise ValueError("Pinned scoring marks mismatch")
    s["kickoff"]=kickoff_utc(s)
    raw=raw.merge(receiver,on=["game_id","play_id"],how="left",indicator=True,validate="one_to_one",sort=False)
    if not raw._merge.eq("both").all():raise ValueError("Missing pinned receiver mark")
    p=link(p,raw.drop(columns="_merge"));p,d,o,truth,cols,source=bridge(p,d,s,pre)
    a,_=prepare(u,t,s);rates=setup_rates(e);tick=time.perf_counter()
    c,x,v,j=evaluate(p,d,o,truth,cols,s,a,rates,pp,points,box,out,pilot,panel)
    if set(c.game_id)&pilot:raise ValueError("Pilot overlap")
    if x.empty or v.empty:raise ValueError("No valid paths")
    verify_replay(x,v,c,base_players,base_scores,base_audit)
    rows=[];scores=[]
    for model in ("integrated","cdf_hybrid"):
        px=x.loc[x.model.eq(model)]
        gv=v.loc[v.model.isin([model,"empirical"])].copy()
        gv.loc[gv.model.eq(model),"model"]="integrated"
        pr,sr=summarize(px,gv,marginal)
        rows.extend([dict(model=model,**z) for z in pr])
        scores.extend([dict(model=model,**z) for z in sr])
    # Pair hybrid versus original integrated to measure incremental change.
    k=KEY
    z=x.loc[x.model.eq("cdf_hybrid")&x.comparable].merge(x.loc[x.model.eq("integrated"),k+["crps","pred"]],on=k,validate="one_to_one",suffixes=("","_original"))
    z=z.loc[z.active]
    delta=z.crps-z.crps_original
    changes=dict(player_crps_delta=float(delta.mean()),player_crps_ci=paired_ci(z,delta),
        player_mae_delta=float(((z.pred-z.actual).abs()-(z.pred_original-z.actual).abs()).mean()))
    a1=v.loc[v.model.eq("cdf_hybrid")&v.scope.eq("final")]
    b1=v.loc[v.model.eq("integrated")&v.scope.eq("final")]
    q=a1.merge(b1,on=["game_id","season","week"],suffixes=("","_original"),validate="one_to_one")
    ds=q.margin_crps+q.total_crps-q.margin_crps_original-q.total_crps_original
    changes.update(final_score_crps_delta=float(ds.mean()),final_score_crps_ci=paired_ci(q,ds))
    changes.update(mean_cdf_ess=float(c.cdf_ess.mean()),min_cdf_ess=float(c.cdf_ess.min()),cdf_damped=int(c.cdf_damped.sum()),cdf_success=int(c.cdf_success.sum()),mean_cdf_error=float(c.cdf_error.mean()),mean_cdf_error_raw=float(c.cdf_error_raw.mean()))
    c.to_csv(out/"path_audit.csv",index=False);x.to_parquet(out/"player_scores.parquet",index=False);v.to_parquet(out/"game_scores.parquet",index=False);j.to_csv(out/"joint_ppr.csv",index=False)
    pd.DataFrame(rows).to_csv(out/"player_comparisons.csv",index=False);pd.DataFrame(scores).to_csv(out/"game_comparisons.csv",index=False)
    audit=dict(games=len(c),matched=int(c.matched.sum()),attempted=int(len(c)*N),valid=int(c.paths.sum()),seconds=time.perf_counter()-tick,
        simulation_seconds=float(c.simulation_seconds.sum()),min_valid=int(c.paths.min()),td_geometry_mismatch=int(c.td_geometry_mismatch.sum()),
        td_points_exceed_score=int(c.td_points_exceed_score.sum()),unsupported_off_td=int(c.unsupported_off_td.sum()),unsupported_fumbles=int(c.unsupported_fumbles.sum()),
        pilot_excluded=len(pilot))
    report=dict(audit=audit,players=rows,scores=scores,changes=changes,source=source,sha256={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in paths},
      limitations=["Same Phase38 416-game retrospective nonpilot sample and exact replay assertions; 4096 attempts/game. One fixed CDF KL penalty1; calibrate empirical margin/total distributions on existing common score/player support, starting from Phase36 weights with 50% relative ESS floor.",
        "Compare regulation/final score and full-PPR errors against the original integrated, empirical score, component and standalone marginal baselines. Overtime score kernel remains empirical; no OT player credits. No prospective holdout; this cohort has now been examined.",
        "No production changes; unsupported score and turnover events remain. If hybrid does not provide clear improvement, keep separate score and fantasy forecast products rather than force a single distribution."])
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("FINAL_BRIDGE_AUDIT",json.dumps(audit),flush=True)
    print("FINAL_BRIDGE_PLAYERS",json.dumps([r for r in rows if r["segment"]=="prior5"]),flush=True)
    print("FINAL_BRIDGE_SCORES",json.dumps(scores),flush=True)
    print("FINAL_BRIDGE_CHANGES",json.dumps(changes),flush=True)
if __name__=="__main__":
    import sys
    if "--self-test" in sys.argv:unittest.main(argv=[sys.argv[0]])
    else:main()
