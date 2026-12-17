"""Numerical convergence of coherent regulation+player path simulation.
Use one large simulation per game, nested attempted-path prefixes,
and identical prior-only calibration at every sample size.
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

N=10000
SIZES=(256,1024,4096,10000)

def evaluate(p,d,opens,truth,cols,s,a,rates,ppr,points,box,out):
    # 2 deterministic games/week; sample before any actual performance filter.
    g=points.loc[points.model.eq("rich_half3"),["game_id","ph","pa"]].merge(s[["game_id","season","week","home_team","away_team"]],on="game_id",validate="one_to_one")
    g=g.loc[g.season.ge(2020)&g.game_id.isin(a.game_id)&g.game_id.isin(truth.game_id)].copy()
    g["sample"]=[zlib.crc32((str(x)+"|actor-pilot-v1").encode()) for x in g.game_id]
    g=g.sort_values("sample").groupby(["season","week"],sort=False).head(2)
    # Predeclared sample: two games per early season, eight each 2025/26.
    g=g.sort_values("sample")
    g=g.loc[g.groupby("season").cumcount()<np.where(g.season.ge(2025),8,2)].copy()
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
            # Store immutable, correlated path-level stat credits for reuse.
            # This is the supported regulation path summary, not raw play logs.
            np.savez_compressed(out/(r.game_id+".npz"),path_index=accepted,score=sc,half=h,script=t,
               home_ids=np.asarray(observer.players[0],dtype="U"),away_ids=np.asarray(observer.players[1],dtype="U"),
               home_stats=observer.arr[0],away_stats=observer.arr[1],home_lost=observer.lost[0],away_lost=observer.lost[1],
               candidate_ids=v.player_id.to_numpy(dtype="U"),candidate_teams=v.team.to_numpy(dtype="U"),full_ppr=full)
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
                for j,z in enumerate(v.itertuples(index=False)):
                    grades.append(dict(game_id=r.game_id,team=z.team,player_id=z.player_id,season=int(yr),week=int(r.week),position=z.prior_pos,
                      active=bool(z.active_prior),comparable=comparable,n=n,actual=float(actual[j]),pred=float(center[j]),component=float(z.component),
                      crps=float(crps[j]),p10=float(lo[j]),p90=float(hi[j]),covered=bool(lo[j]<=actual[j]<=hi[j]),
                      prob10=float(weight[fp[:,j]>=10].sum()),prob20=float(weight[fp[:,j]>=20].sum())))
        print("INTEGRATED_CONVERGENCE_FOLD",json.dumps(dict(season=int(yr),week=int(wk),games=len(q))),flush=True)
    return pd.DataFrame(audits),pd.DataFrame(grades),pd.DataFrame(teams),has_ot

def summarize(x,g):
    keys=["game_id","team","player_id"]
    ref=x.loc[x.n.eq(N),keys+["pred","p10","p90","prob10","prob20"]].rename(columns={k:k+"_ref" for k in ["pred","p10","p90","prob10","prob20"]})
    z=x.merge(ref,on=keys,validate="many_to_one")
    base=g.loc[g.n.eq(N),["game_id","home_pred","away_pred","home_win","tie","away_win","margin_mean","total_mean"]]
    v=g.merge(base,on="game_id",suffixes=("","_ref"),validate="many_to_one")
    players=[];scores=[]
    for n,w in z.groupby("n"):
        for segment,q in (("all",w),("prior5",w.loc[w.active])):
            for pos,r in [("ALL",q)]+list(q.groupby("position")):
                if r.empty:continue
                actual=r.loc[r.comparable]
                row=dict(n=int(n),segment=segment,position=pos,rows=len(r),games=int(r.game_id.nunique()),scored=len(actual))
                for k in ("pred","p10","p90","prob10","prob20"):
                    d=(r[k]-r[k+"_ref"]).abs()
                    row[k+"_reference_mae"]=float(d.mean());row[k+"_reference_p95"]=float(d.quantile(.95))
                if len(actual):
                    row.update(mae=float((actual.pred-actual.actual).abs().mean()),component_mae=float((actual.component-actual.actual).abs().mean()),
                        crps=float(actual.crps.mean()),coverage80=float(actual.covered.mean()),width80=float((actual.p90-actual.p10).mean()))
                players.append(row)
    for n,w in v.groupby("n"):
        row=dict(n=int(n),games=len(w),mean_valid=float(w.valid_paths.mean()),min_valid=int(w.valid_paths.min()),
            mean_effective_paths=float(w.effective_paths.mean()),min_ess=float(w.ess.min()),calibration_seconds=float(w.calibration_seconds.mean()),
            score_mae=float((np.abs(w.home_pred-w.home_actual)+np.abs(w.away_pred-w.away_actual)).mean()/2),
            score_crps=float(w.score_crps.mean()),win_brier=float(w.win_brier.mean()))
        for k in ("home_pred","away_pred","home_win","tie","away_win","margin_mean","total_mean"):
            d=(w[k]-w[k+"_ref"]).abs();row[k+"_reference_mae"]=float(d.mean());row[k+"_reference_p95"]=float(d.quantile(.95))
        scores.append(row)
    return players,scores

class Tests(unittest.TestCase):
    def test_prefix(self):
        accepted=np.array([0,2,3,5,8]);np.testing.assert_array_equal(accepted[accepted<5],[0,2,3])

def main():
    root=Path("reports");out=root/"integrated_convergence";out.mkdir(parents=True,exist_ok=True)
    drive=root/"drive_transition_research";old=root/"path_actor_pilot";full=root/"path_full_ppr"
    paths=[drive/"joint_snap_transitions.parquet",drive/"observed_drive_intervals.parquet",drive/"prestart_scoring.csv",
      root/"play_outcome_research/observed_outcome_transitions.parquet",root/"feature_family_ablation/retrieved_schedule.parquet",
      root/"availability_audit/availability_predictions.parquet",root/"touchdown_research/touchdown_predictions.parquet",
      root/"positional_efficiency/player_efficiency_predictions.parquet",root/"ppr_research/ppr_predictions.parquet",root/"recency_research/point_forecasts.parquet",
      old/"retrieved_receiver_marks.parquet",root/"ppr_research/ppr_source.parquet",full/"retrieved_scoring_marks.parquet"]
    p,d=pd.read_parquet(paths[0]),pd.read_parquet(paths[1]);pre=pd.read_csv(paths[2])
    raw,s,u,t,e,pp,points,receiver,box,marks=[pd.read_parquet(f) for f in paths[3:]]
    box=box.merge(marks,on=KEY,validate="one_to_one")
    if len(box)!=len(marks):raise ValueError("Pinned scoring marks mismatch")
    s["kickoff"]=kickoff_utc(s)
    raw=raw.merge(receiver,on=["game_id","play_id"],how="left",indicator=True,validate="one_to_one",sort=False)
    if not raw._merge.eq("both").all():raise ValueError("Missing pinned receiver mark")
    p=link(p,raw.drop(columns="_merge"));p,d,o,truth,cols,source=bridge(p,d,s,pre)
    a,_=prepare(u,t,s);rates=setup_rates(e);tick=time.perf_counter()
    c,x,v,_=evaluate(p,d,o,truth,cols,s,a,rates,pp,points,box,out)
    if x.empty or v.empty:raise ValueError("No valid paths")
    # Require common game and player coverage across sample budgets; retain
    # any failed games in coverage output, never silently omit them.
    common=v.groupby("game_id").n.nunique()
    common=common.loc[common.eq(len(SIZES))].index
    rows,scores=summarize(x.loc[x.game_id.isin(common)],v.loc[v.game_id.isin(common)])
    c.to_csv(out/"path_audit.csv",index=False);x.to_parquet(out/"player_scores.parquet",index=False);v.to_parquet(out/"game_scores.parquet",index=False)
    pd.DataFrame(rows).to_csv(out/"player_comparisons.csv",index=False);pd.DataFrame(scores).to_csv(out/"game_comparisons.csv",index=False)
    audit=dict(games=len(c),common_games=len(common),attempted=int(len(c)*N),valid=int(c.paths.sum()),seconds=time.perf_counter()-tick,
        simulation_seconds=float(c.simulation_seconds.sum()),min_valid=int(c.paths.min()),td_geometry_mismatch=int(c.td_geometry_mismatch.sum()),
        td_points_exceed_score=int(c.td_points_exceed_score.sum()),unsupported_off_td=int(c.unsupported_off_td.sum()),unsupported_fumbles=int(c.unsupported_fumbles.sum()))
    report=dict(audit=audit,players=rows,scores=scores,source=source,sha256={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in paths},
      limitations=["26-game deterministic pilot (two per 2020–24 season, eight per 2025–26 season), 10000 attempted regulation paths/game; prefixes 256/1024/4096/10000 of accepted path IDs with calibration refit at each size.",
        "Nested prefixes measure numerical differences relative to a finite 10000-path reference, not true population error or independent forecast gains. No claim that 10000 paths improve model accuracy. Actual PPR only non-OT games.",
        "Path summary NPZ artifacts retain score, half, script, player credits and full PPR, not raw play sequence. Score forecast and player calibration are prior-only. Remaining unsupported score/turnover events and empirical terminal transitions, no OT or production change."])
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("INTEGRATED_CONVERGENCE_AUDIT",json.dumps(audit),flush=True)
    print("INTEGRATED_CONVERGENCE_PLAYERS",json.dumps([r for r in rows if r["segment"]=="prior5"]),flush=True)
    print("INTEGRATED_CONVERGENCE_SCORES",json.dumps(scores),flush=True)
if __name__=="__main__":
    import sys
    if "--self-test" in sys.argv:unittest.main(argv=[sys.argv[0]])
    else:main()
