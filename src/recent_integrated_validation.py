"""Frozen Phase36 integrated challenger on recent nonpilot games.
Retrospective transfer validation, not a pristine prospective holdout.
"""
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
from path_joint_tilt import tilt
from advanced_game_tournament import distribution
from final_score_research import validate,compress,extend,ot_kernel,grade_one

N=4096
SIZES=(N,)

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
                for name,paths,pw in (("integrated",score_paths,weight),("empirical",empirical,ew)):
                    paths,pw=compress(paths,pw)
                    final,fw=extend(paths,pw,inc,ip)
                    for scope,sp,sw,sy in (("regulation",paths,pw,y),("final",final,fw,final_y)):
                        z=grade_one(sp,sw,*sy)
                        teams.append(dict(game_id=r.game_id,season=int(yr),week=int(r.week),model=name,scope=scope,
                             score_mae=float(np.abs(sw@sp-sy).mean()),**z))
                audits[-1].update(ess=float(info["ess"]),calibration_seconds=calibration_seconds)
                # Numerical convergence can be assessed for OT games too;
                # actual fantasy scoring is only comparable on non-OT games.
                comparable=bool(has_ot and pd.notna(ot.get(r.game_id,np.nan)) and float(ot[r.game_id])==0)
                actual=v.actual.to_numpy(float);lo,hi=weighted_bounds(fp,weight);crps=weighted_crps(fp,weight,actual)
                if comparable and eligible.any():
                    for side in ("home","away","game"):
                        mask=eligible if side=="game" else eligible&v.team.eq(r.home_team if side=="home" else r.away_team).to_numpy()
                        if not mask.any():continue
                        sums=fp[:,mask].sum(1);ay=float(actual[mask].sum())
                        joint.append(dict(game_id=r.game_id,season=int(yr),week=int(r.week),scope=side,players=int(mask.sum()),
                             actual=ay,pred=float(weight@sums),crps=float(weighted_crps(sums[:,None],weight,np.array([ay]))[0])))
                for j,z in enumerate(v.itertuples(index=False)):
                    grades.append(dict(game_id=r.game_id,team=z.team,player_id=z.player_id,season=int(yr),week=int(r.week),position=z.prior_pos,
                      active=bool(z.active_prior),comparable=comparable,n=n,actual=float(actual[j]),pred=float(center[j]),component=float(z.component),
                      crps=float(crps[j]),p10=float(lo[j]),p90=float(hi[j]),covered=bool(lo[j]<=actual[j]<=hi[j]),
                      prob10=float(weight[fp[:,j]>=10].sum()),prob20=float(weight[fp[:,j]>=20].sum())))
        print("RECENT_VALIDATION_FOLD",json.dumps(dict(season=int(yr),week=int(wk),games=len(q))),flush=True)
    return pd.DataFrame(audits),pd.DataFrame(grades),pd.DataFrame(teams),pd.DataFrame(joint)



def paired_ci(z,delta):
    c=z.assign(delta=delta).groupby(["season","week"]).delta.agg(["sum","size"])
    ix=np.random.default_rng(42).integers(len(c),size=(1000,len(c)))
    v=c["sum"].to_numpy()[ix].sum(1)/c["size"].to_numpy()[ix].sum(1)
    return [float(t) for t in np.quantile(v,[.025,.975])]

def summarize(x,g,marginal):
    b=marginal.loc[marginal.anchor.eq("blend75")&marginal.model.eq("empirical_local"),KEY+["actual","mean","crps","cover80","width80","prob10","prob20"]]
    b=b.rename(columns={k:"marginal_"+k for k in b if k not in KEY})
    x=x.loc[x.comparable].copy();z=x.merge(b,on=KEY,validate="one_to_one")
    if len(z)!=len(x):raise ValueError("Marginal coverage mismatch")
    np.testing.assert_allclose(z.actual,z.marginal_actual)
    players=[];scores=[]
    for window,w in (("all",z),("2025",z.loc[z.season.eq(2025)]),("2026",z.loc[z.season.eq(2026)])):
        for segment,q in (("all",w),("prior5",w.loc[w.active])):
            for pos,r in [("ALL",q)]+list(q.groupby("position")):
                if r.empty:continue
                d=r.crps-r.marginal_crps
                mae=(r.pred-r.actual).abs();base=(r.component-r.actual).abs()
                players.append(dict(window=window,segment=segment,position=pos,n=len(r),games=int(r.game_id.nunique()),
                    mae=float(mae.mean()),component_mae=float(base.mean()),mae_delta_ci=paired_ci(r,mae-base),
                    crps=float(r.crps.mean()),marginal_crps=float(r.marginal_crps.mean()),crps_delta_ci=paired_ci(r,d),
                    bias=float((r.pred-r.actual).mean()),coverage80=float(r.covered.mean()),marginal_cover80=float(r.marginal_cover80.mean()),
                    width80=float((r.p90-r.p10).mean()),marginal_width80=float(r.marginal_width80.mean()),
                    brier10=float(((r.prob10-r.actual.ge(10))**2).mean()),marginal_brier10=float(((r.marginal_prob10-r.actual.ge(10))**2).mean()),
                    brier20=float(((r.prob20-r.actual.ge(20))**2).mean()),marginal_brier20=float(((r.marginal_prob20-r.actual.ge(20))**2).mean())))
    for window,w in (("all",g),("2025",g.loc[g.season.eq(2025)]),("2026",g.loc[g.season.eq(2026)])):
        for scope,q in w.groupby("scope"):
            a=q.loc[q.model.eq("integrated")];b=q.loc[q.model.eq("empirical")]
            j=a.merge(b,on=["game_id","season","week"],suffixes=("","_base"),validate="one_to_one")
            if len(j)!=len(a) or len(j)!=len(b):raise ValueError("Score coverage mismatch")
            row=dict(window=window,scope=scope,games=len(j))
            for k in ("score_mae","margin_crps","total_crps","brier","logloss","winner_correct","margin80","total80"):
                row[k]=float(j[k].mean());row["empirical_"+k]=float(j[k+"_base"].mean())
            row["crps_sum_ci"]=paired_ci(j,j.margin_crps+j.total_crps-j.margin_crps_base-j.total_crps_base)
            scores.append(row)
    return players,scores

class Tests(unittest.TestCase):
    def test_ci(self):
        z=pd.DataFrame(dict(season=[2025,2026],week=[1,1]))
        np.testing.assert_allclose(paired_ci(z,np.array([2.,2.])),[2.,2.])

def main():
    root=Path("reports");out=root/"recent_integrated_validation";out.mkdir(parents=True,exist_ok=True)
    drive=root/"drive_transition_research";old=root/"path_actor_pilot";full=root/"path_full_ppr"
    paths=[drive/"joint_snap_transitions.parquet",drive/"observed_drive_intervals.parquet",drive/"prestart_scoring.csv",
      root/"play_outcome_research/observed_outcome_transitions.parquet",root/"feature_family_ablation/retrieved_schedule.parquet",
      root/"availability_audit/availability_predictions.parquet",root/"touchdown_research/touchdown_predictions.parquet",
      root/"positional_efficiency/player_efficiency_predictions.parquet",root/"ppr_research/ppr_predictions.parquet",root/"recency_research/point_forecasts.parquet",
      old/"retrieved_receiver_marks.parquet",root/"ppr_research/ppr_source.parquet",full/"retrieved_scoring_marks.parquet",
      old/"path_audit.csv",root/"long_game_benchmark/panel.parquet",root/"ppr_distribution/distribution_predictions.parquet"]
    p,d=pd.read_parquet(paths[0]),pd.read_parquet(paths[1]);pre=pd.read_csv(paths[2])
    raw,s,u,t,e,pp,points,receiver,box,marks=[pd.read_parquet(f) for f in paths[3:13]]
    pilot=set(pd.read_csv(paths[13]).game_id);panel,marginal=[pd.read_parquet(f) for f in paths[14:]]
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
    rows,scores=summarize(x,v,marginal)
    c.to_csv(out/"path_audit.csv",index=False);x.to_parquet(out/"player_scores.parquet",index=False);v.to_parquet(out/"game_scores.parquet",index=False);j.to_csv(out/"joint_ppr.csv",index=False)
    pd.DataFrame(rows).to_csv(out/"player_comparisons.csv",index=False);pd.DataFrame(scores).to_csv(out/"game_comparisons.csv",index=False)
    audit=dict(games=len(c),matched=int(c.matched.sum()),attempted=int(len(c)*N),valid=int(c.paths.sum()),seconds=time.perf_counter()-tick,
        simulation_seconds=float(c.simulation_seconds.sum()),min_valid=int(c.paths.min()),td_geometry_mismatch=int(c.td_geometry_mismatch.sum()),
        td_points_exceed_score=int(c.td_points_exceed_score.sum()),unsupported_off_td=int(c.unsupported_off_td.sum()),unsupported_fumbles=int(c.unsupported_fumbles.sum()),
        pilot_excluded=len(pilot))
    report=dict(audit=audit,players=rows,scores=scores,source=source,sha256={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in paths},
      limitations=["All eligible recent 2025–26 games outside the Phase32–36 deterministic pilot; frozen Phase36 settings, 4096 attempted paths/game, prior-only training. Reused seasons informed earlier components, so not a pristine holdout or prospective test.",
        "Compare paired week-cluster intervals against empirical score distribution with common prior-era overtime score kernel, standalone marginal PPR distribution and component point forecast. Player PPR scored only non-OT games. No OT player path or complete rules engine.",
        "Joint active-player sum CRPS archived as a diagnostic, not compared against an independent aggregate baseline. Retained paths use modeled fumble proxy and empirical terminal bridges, unsupported marks explicitly audited. No production change."])
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("RECENT_VALIDATION_AUDIT",json.dumps(audit),flush=True)
    print("RECENT_VALIDATION_PLAYERS",json.dumps([r for r in rows if r["segment"]=="prior5"]),flush=True)
    print("RECENT_VALIDATION_SCORES",json.dumps(scores),flush=True)
if __name__=="__main__":
    import sys
    if "--self-test" in sys.argv:unittest.main(argv=[sys.argv[0]])
    else:main()
