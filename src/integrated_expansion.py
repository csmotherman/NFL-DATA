"""Frozen integrated model on games disjoint from Phase32–37 pilots.
Retrospective expansion, not a pristine holdout: other model components
were previously selected on these historical seasons.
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
from final_score_research import extend,ot_kernel,grade_one
N=4096
SIZES=(N,)

def evaluate(p,d,opens,truth,cols,s,a,rates,ppr,points,box,out,panel,pilot):
    # Choose two additional games per week, excluding the entire pilot.
    g=points.loc[points.model.eq("rich_half3"),["game_id","ph","pa"]].merge(s[["game_id","season","week","home_team","away_team"]],on="game_id",validate="one_to_one")
    g=g.loc[g.season.ge(2020)&g.game_id.isin(a.game_id)&g.game_id.isin(truth.game_id)].copy()
    g["sample"]=[zlib.crc32((str(x)+"|actor-pilot-v1").encode()) for x in g.game_id]
    g=g.loc[~g.game_id.isin(pilot.game_id)&g.game_id.isin(panel.game_id)].copy()
    g["sample"]=[zlib.crc32((str(x)+"|phase38-new-games").encode()) for x in g.game_id]
    g=g.sort_values("sample").groupby(["season","week"],sort=False).head(2).copy()
    if set(g.game_id)&set(pilot.game_id):raise ValueError("Pilot overlap")
    hist=points.loc[points.model.eq("rich_half3"),["game_id","ph","pa"]].merge(panel[["game_id","season","home_points","away_points","home_score","away_score"]],on="game_id",how="right",validate="one_to_one")
    final_truth=panel.set_index("game_id")
    g[["game_id","season","week"]].to_csv(out/"sampled_games.csv",index=False)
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
    audits=[];grades=[];teams=[];game_grades=[];joint=[]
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
            # Store forecasts only; no large redundant raw path archive.
            # This is the supported regulation path summary, not raw play logs.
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
                earlier=hist.loc[hist.season.between(int(yr)-3,int(yr)-1)&hist.ph.notna()&hist.pa.notna()]
                if len(earlier)<250:raise ValueError("Insufficient score baseline history")
                empirical,ew=distribution(r,earlier,True)
                inc,pr=ot_kernel(hist,int(yr),r.ph-r.pa,"era_local")
                yf=final_truth.loc[r.game_id,["home_score","away_score"]].to_numpy(float)
                np.testing.assert_allclose(y,final_truth.loc[r.game_id,["home_points","away_points"]].to_numpy(float))
                for name,sp,pw in (("integrated",score_paths,weight),("empirical",empirical,ew)):
                    reg=grade_one(sp,pw,y[0],y[1]);f,fw=extend(sp,pw,inc,pr);fin=grade_one(f,fw,yf[0],yf[1])
                    for stage,zg in (("regulation",reg),("final",fin)):
                        game_grades.append(dict(game_id=r.game_id,season=int(yr),week=int(r.week),model=name,stage=stage,**zg))
                margin=score_paths[:,0]-score_paths[:,1];total=score_paths.sum(1)
                win=weight[margin>0].sum();tie=weight[margin==0].sum()
                teams.append(dict(game_id=r.game_id,season=int(yr),week=int(r.week),n=n,valid_paths=int(keep.sum()),ess=info["ess"],
                    effective_paths=float(info["ess"]*keep.sum()),calibration_seconds=calibration_seconds,
                    home_actual=float(y[0]),away_actual=float(y[1]),home_pred=float(score[0]),away_pred=float(score[1]),
                    home_win=float(win),tie=float(tie),away_win=float(1-win-tie),margin_mean=float(weight@margin),total_mean=float(weight@total),
                    score_crps=float(weighted_crps(score_paths,weight,y).mean()),score_shift=float(np.abs(score-score_target).mean()),
                    win_brier=float(np.square(np.array([win,tie,1-win-tie])-np.array([y[0]>y[1],y[0]==y[1],y[0]<y[1]])).sum())))
                # Numerical convergence can be assessed for OT games too;
                # actual fantasy scoring is only comparable on non-OT games.
                comparable=bool(has_ot and pd.notna(ot.get(r.game_id,np.nan)) and float(ot[r.game_id])==0)
                actual=v.actual.to_numpy(float);lo,hi=weighted_bounds(fp,weight);crps=weighted_crps(fp,weight,actual)
                if comparable:
                    # A joint fantasy metric on active candidates in the
                    # same game. CRPS of their sum is not marginal CRPS.
                    for label,mask in (("all_active",eligible),("home_active",eligible&v.team.eq(r.home_team).to_numpy()),("away_active",eligible&v.team.eq(r.away_team).to_numpy())):
                        if mask.any():
                            vv=fp[:,mask].sum(1);obs=float(actual[mask].sum())
                            joint.append(dict(game_id=r.game_id,season=int(yr),week=int(r.week),group=label,players=int(mask.sum()),sum_actual=obs,sum_pred=float(weight@vv),sum_crps=float(weighted_crps(vv[:,None],weight,np.array([obs]))[0])))
                for j,z in enumerate(v.itertuples(index=False)):
                    grades.append(dict(game_id=r.game_id,team=z.team,player_id=z.player_id,season=int(yr),week=int(r.week),position=z.prior_pos,
                      active=bool(z.active_prior),comparable=comparable,n=n,actual=float(actual[j]),pred=float(center[j]),component=float(z.component),
                      crps=float(crps[j]),p10=float(lo[j]),p90=float(hi[j]),covered=bool(lo[j]<=actual[j]<=hi[j]),
                      prob10=float(weight[fp[:,j]>=10].sum()),prob20=float(weight[fp[:,j]>=20].sum())))
        print("EXPANSION_FOLD",json.dumps(dict(season=int(yr),week=int(wk),games=len(q))),flush=True)
    return pd.DataFrame(audits),pd.DataFrame(grades),pd.DataFrame(teams),pd.DataFrame(game_grades),pd.DataFrame(joint)

def interval(z,col):
    q=z.groupby(["season","week"])[col].agg(["sum","size"])
    ix=np.random.default_rng(42).integers(len(q),size=(1000,len(q)))
    v=q["sum"].to_numpy()[ix].sum(1)/q["size"].to_numpy()[ix].sum(1)
    return np.quantile(v,[.025,.975]).tolist()

def windows(x):
    return [("all",x),("2020_24",x.loc[x.season.between(2020,2024)]),("2025",x.loc[x.season.eq(2025)]),("2026",x.loc[x.season.eq(2026)])]

def player_summary(x,marginal):
    b=marginal.loc[marginal.anchor.eq("blend75")&marginal.model.eq("empirical_local"),KEY+["actual","mean","crps","cover80","width80","prob10","prob20"]]
    b=b.rename(columns={k:"base_"+k for k in b if k not in KEY})
    a=x.loc[x.comparable].copy()
    z=a.merge(b,on=KEY,validate="one_to_one")
    if len(z)!=len(a):raise ValueError("Missing matched standalone benchmark")
    np.testing.assert_allclose(z.actual,z.base_actual)
    rows=[]
    for window,v in windows(z):
        for seg,g in (("all",v),("prior5",v.loc[v.active])):
            for role,q in [("ALL",g)]+list(g.groupby("position")):
                if q.empty:continue
                q=q.assign(delta_crps=q.crps-q.base_crps,delta_mae=(q.pred-q.actual).abs()-(q.component-q.actual).abs())
                rows.append(dict(window=window,segment=seg,position=role,n=len(q),games=int(q.game_id.nunique()),
                  mae=float((q.pred-q.actual).abs().mean()),component_mae=float((q.component-q.actual).abs().mean()),marginal_mae=float((q.base_mean-q.actual).abs().mean()),
                  crps=float(q.crps.mean()),marginal_crps=float(q.base_crps.mean()),coverage80=float(q.covered.mean()),marginal_cover80=float(q.base_cover80.mean()),
                  width80=float((q.p90-q.p10).mean()),marginal_width80=float(q.base_width80.mean()),
                  brier10=float(((q.prob10-q.actual.ge(10))**2).mean()),marginal_brier10=float(((q.base_prob10-q.actual.ge(10))**2).mean()),
                  brier20=float(((q.prob20-q.actual.ge(20))**2).mean()),marginal_brier20=float(((q.base_prob20-q.actual.ge(20))**2).mean()),
                  delta_crps_ci=interval(q,"delta_crps"),delta_mae_ci=interval(q,"delta_mae")))
    return rows

def game_summary(v):
    rows=[]
    for window,g in windows(v):
        for stage,q in g.groupby("stage"):
            a=q.loc[q.model.eq("integrated")].copy()
            b=q.loc[q.model.eq("empirical")].copy()
            z=a.merge(b,on=["game_id","season","week","stage"],suffixes=("","_base"),validate="one_to_one")
            if len(z)!=len(a) or len(z)!=len(b):raise ValueError("Unmatched game score")
            z["crps_delta"]=z.margin_crps+z.total_crps-z.margin_crps_base-z.total_crps_base
            row=dict(window=window,stage=stage,games=len(z),crps_delta_ci=interval(z,"crps_delta"))
            for k in ("margin_crps","total_crps","brier","logloss","winner_correct","margin_mae","total_mae","margin80","total80"):
                row[k]=float(z[k].mean());row[k+"_base"]=float(z[k+"_base"].mean())
            rows.append(row)
    return rows

class Tests(unittest.TestCase):
    def test_interval(self):
        z=pd.DataFrame(dict(season=[2020,2020],week=[1,2],d=[.5,.5]))
        np.testing.assert_allclose(interval(z,"d"),[.5,.5])

def main():
    root=Path("reports");out=root/"integrated_expansion";out.mkdir(parents=True,exist_ok=True)
    drive=root/"drive_transition_research";old=root/"path_actor_pilot";full=root/"path_full_ppr"
    paths=[drive/"joint_snap_transitions.parquet",drive/"observed_drive_intervals.parquet",drive/"prestart_scoring.csv",
      root/"play_outcome_research/observed_outcome_transitions.parquet",root/"feature_family_ablation/retrieved_schedule.parquet",
      root/"availability_audit/availability_predictions.parquet",root/"touchdown_research/touchdown_predictions.parquet",
      root/"positional_efficiency/player_efficiency_predictions.parquet",root/"ppr_research/ppr_predictions.parquet",root/"recency_research/point_forecasts.parquet",
      old/"retrieved_receiver_marks.parquet",root/"ppr_research/ppr_source.parquet",full/"retrieved_scoring_marks.parquet",
      root/"long_game_benchmark/panel.parquet",root/"ppr_distribution/distribution_predictions.parquet",old/"path_audit.csv"]
    p,d=pd.read_parquet(paths[0]),pd.read_parquet(paths[1]);pre=pd.read_csv(paths[2])
    raw,s,u,t,e,pp,points,receiver,box,marks,panel,marginal=[pd.read_parquet(f) for f in paths[3:-1]]
    pilot=pd.read_csv(paths[-1]);box=box.merge(marks,on=KEY,validate="one_to_one")
    if len(box)!=len(marks):raise ValueError("Pinned scoring marks mismatch")
    s["kickoff"]=kickoff_utc(s)
    raw=raw.merge(receiver,on=["game_id","play_id"],how="left",indicator=True,validate="one_to_one",sort=False)
    if not raw._merge.eq("both").all():raise ValueError("Missing pinned receiver mark")
    p=link(p,raw.drop(columns="_merge"));p,d,o,truth,cols,source=bridge(p,d,s,pre)
    a,_=prepare(u,t,s);rates=setup_rates(e);tick=time.perf_counter()
    c,x,v,f,j=evaluate(p,d,o,truth,cols,s,a,rates,pp,points,box,out,panel,pilot)
    if x.empty or f.empty:raise ValueError("Empty expansion")
    rows=player_summary(x,marginal);scores=game_summary(f)
    c.to_csv(out/"path_audit.csv",index=False);x.to_parquet(out/"player_scores.parquet",index=False);v.to_parquet(out/"game_means.parquet",index=False)
    f.to_parquet(out/"score_distribution_scores.parquet",index=False);j.to_parquet(out/"joint_fantasy_sums.parquet",index=False)
    pd.DataFrame(rows).to_csv(out/"player_comparisons.csv",index=False);pd.DataFrame(scores).to_csv(out/"game_comparisons.csv",index=False)
    audit=dict(games=len(c),matched=int(c.matched.sum()),pilot_overlap=int(c.game_id.isin(pilot.game_id).sum()),attempted=int(len(c)*N),valid=int(c.paths.sum()),seconds=time.perf_counter()-tick,
      simulation_seconds=float(c.simulation_seconds.sum()),td_geometry_mismatch=int(c.td_geometry_mismatch.sum()),td_points_exceed_score=int(c.td_points_exceed_score.sum()),
      unsupported_off_td=int(c.unsupported_off_td.sum()),unsupported_fumbles=int(c.unsupported_fumbles.sum()))
    report=dict(audit=audit,players=rows,scores=scores,source=source,sha256={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in paths},
      limitations=["Two predeclared additional games/week from 2020–26, exclude all 242 Phase32 pilot games. 4096 attempts/game; frozen path_share, geometry, full PPR and tilt_025. Retrospective disjoint game sample, not untouched seasons or prospective holdout; component selection used these years.",
        "Empirical score baseline uses three prior seasons of rich_half3 residual pairs; both models use same era_local overtime score kernel. Final score is an empirical OT extension, not a simulated OT player script. Fantasy actual scoring restricted to non-OT games. Joint active candidate sum CRPS diagnostic only, no matched joint baseline.",
        "Fumble identity proxy and unsupported events remain. No production changes. No new parameter tuning."])
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("EXPANSION_AUDIT",json.dumps(audit),flush=True)
    print("EXPANSION_PLAYERS",json.dumps([r for r in rows if r["segment"]=="prior5" and (r["position"]=="ALL" or r["window"]=="all")]),flush=True)
    print("EXPANSION_SCORES",json.dumps(scores),flush=True)
if __name__=="__main__":
    import sys
    if "--self-test" in sys.argv:unittest.main(argv=[sys.argv[0]])
    else:main()
