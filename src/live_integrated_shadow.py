"""Week 15 prospective integrated regulation shadow using frozen Phase36.
No actual target outcomes required or read. All candidate availability unverified.
"""
from pathlib import Path
import json,hashlib,time,unittest,zlib
import numpy as np
import pandas as pd
from chronology_audit import kickoff_utc
from team_play_policy_research import release_history
from free_game_research import bridge,make_pool,simulate,anchor_tilt
from conserved_player_counts import prepare,team_setup
from path_actor_pilot import link,IDX,CORE,STATS
from path_role_research import weighted_bounds
from path_full_ppr import TurnoverObserver,prior_remaining,KEY
from path_joint_tilt import tilt

N=10000
def verify_target(s,now):
    if s.empty or s.kickoff.le(now).any():raise ValueError("Target kickoff passed")
    if s[["home_score","away_score"]].notna().any().any():raise ValueError("Target already scored")

def run(target,s,p,d,pre,u,e,td,b,box,out):
    # Historical bridge uses pinned observed rows only. Future schedule
    # is used solely for identity and prior release selection.
    p,d,opens,truth,cols,source=bridge(p,d,s,pre)
    clubs={k:i for i,k in enumerate(sorted(set(p.team)|set(p.opponent_team)))}
    # Legacy assembler requires actual columns for evaluation. Structural
    # placeholders are discarded before inference, not scored as observations.
    a,_=prepare(u.assign(actual=0.),td.assign(actual_td=0.),s)
    a=a.drop(columns="actual")
    groups={k:team_setup(v) for k,v in a.groupby(["game_id","side"],sort=False)}
    rg={k:v for k,v in e.groupby(["game_id","team"],sort=False)}
    pg={k:v for k,v in b.groupby(["game_id","team"],sort=False)}
    audits=[];players=[];games=[]
    for (yr,wk),q in target.groupby(["season","week"]):
        fold=((wk-1)//4)*4+1
        ids=set(release_history(s,yr,fold))
        if ids&set(target.game_id):raise ValueError("Future exposure")
        train=p.loc[p.game_id.isin(ids)]
        if set(train.game_id)!=ids:raise ValueError("Incomplete pinned donor history")
        o=opens.loc[opens.game_id.isin(ids),[f"{k}_{h}" for k in cols for h in (1,2)]].to_numpy(float).reshape(-1,len(cols),2)
        pool,vals=make_pool(train,clubs,"snap")
        donor=train.loc[~train.bridge_bad]
        if len(donor)!=len(vals):raise ValueError("Donor alignment")
        for r in q.itertuples(index=False):
            tick=time.perf_counter()
            m=[groups[(r.game_id,k)] for k in ("home","away")]
            rates=[rg[(r.game_id,k)] for k in (r.home_team,r.away_team)]
            obs=TurnoverObserver(donor,m,rates,zlib.crc32((r.game_id+"|actors").encode()),n=N,model="path_share")
            sc,half,script,di=simulate(r,o,pool,vals,clubs,"snap",1,n=N,observer=obs)
            if len(sc)<.95*N:raise ValueError("Insufficient valid paths "+r.game_id)
            total_td=obs.team_stats[:,:,IDX["passing_tds"]]+obs.team_stats[:,:,IDX["rushing_tds"]]
            if (6*total_td>sc).any():raise ValueError("TD exceeds team score")
            blocks=[]
            for side,team in enumerate((r.home_team,r.away_team)):
                v=pg[(r.game_id,team)].copy()
                lookup={pid:j for j,pid in enumerate(obs.players[side])}
                if not v.player_id.isin(lookup).all():raise ValueError("Missing candidate")
                ix=v.player_id.map(lookup).to_numpy(int)
                core=obs.arr[side][:,ix]@CORE
                ints=obs.arr[side][:,ix,IDX["passing_interceptions"]]
                lost=obs.lost[side][:,ix]
                rem=prior_remaining(box,s,yr,wk,team,v.player_id)
                blocks.append((v,core-2*ints-2*lost+rem[None,:]))
            v=pd.concat([z[0] for z in blocks],ignore_index=True);fp=np.column_stack([z[1] for z in blocks])
            active=v.last6.ge(5).to_numpy();mu=v.component.to_numpy(float)
            prior,_=anchor_tilt(sc,[r.ph,r.pa])
            target_mu=.5*(prior@fp+mu);score_mu=prior@sc
            scales=np.maximum(5.,.5*np.abs(mu[active]))
            features=np.column_stack([sc/7.,fp[:,active]/scales])
            wanted=np.r_[score_mu/7.,target_mu[active]/scales]
            w,info=tilt(features,wanted,prior,.25)
            center=w@fp;lo,hi=weighted_bounds(fp,w);median=np.empty(len(v))
            for j in range(len(v)):
                order=np.argsort(fp[:,j]);i=min(np.searchsorted(np.cumsum(w[order]),.5),len(order)-1);median[j]=fp[order[i],j]
            for j,z in enumerate(v.itertuples(index=False)):
                players.append(dict(game_id=r.game_id,team=z.team,player_id=z.player_id,position=z.prior_pos,
                    point_ppr=float(z.component),distribution_mean=float(center[j]),p10=float(lo[j]),p50=float(median[j]),p90=float(hi[j]),
                    prob10=float(w[fp[:,j]>=10].sum()),prob20=float(w[fp[:,j]>=20].sum()),availability="UNVERIFIED",scope="regulation_only"))
            # Preserve shared weights and all correlated stat summaries, not
            # just marginal quantiles. These are not ordered play logs.
            np.savez_compressed(out/(r.game_id+".npz"),path_index=np.flatnonzero(obs.keep),weights=w,score=sc,half=half,script=script,
                home_ids=np.asarray(obs.players[0],dtype="U"),away_ids=np.asarray(obs.players[1],dtype="U"),
                stat_names=np.asarray(STATS,dtype="U"),home_stats=obs.arr[0],away_stats=obs.arr[1],home_lost=obs.lost[0],away_lost=obs.lost[1],
                candidate_ids=v.player_id.to_numpy(dtype="U"),candidate_teams=v.team.to_numpy(dtype="U"),full_ppr=fp)
            diag=obs.diag.sum(axis=(0,1))
            audit=dict(game_id=r.game_id,attempts=N,valid=len(sc),ess=float(info["ess"]),effective_paths=float(info["ess"]*len(sc)),
                seconds=time.perf_counter()-tick,unsupported_off_td=int(diag[2]),td_geometry_mismatch=int(diag[4]),
                unsupported_fumbles=int(diag[6]-sum(f.sum() for f in obs.lost)),gate_rejections=int(obs.gate_rejections),
                donor_games=len(ids),**{k:v for k,v in di.items() if k!="paths"})
            audits.append(audit)
            score=w@sc
            games.append(dict(game_id=r.game_id,home_team=r.home_team,away_team=r.away_team,scope="regulation_only",
                home_mean=float(score[0]),away_mean=float(score[1]),home_win=float(w[sc[:,0]>sc[:,1]].sum()),tie=float(w[sc[:,0]==sc[:,1]].sum()),
                away_win=float(w[sc[:,0]<sc[:,1]].sum())))
            print("LIVE_PATH_GAME",json.dumps(audit),flush=True)
    return pd.DataFrame(audits),pd.DataFrame(players),games,source

class Tests(unittest.TestCase):
    def test_gate(self):
        s=pd.DataFrame(dict(kickoff=pd.to_datetime(["2026-12-18T01:00Z"],utc=True),home_score=[np.nan],away_score=[np.nan]))
        verify_target(s,pd.Timestamp("2026-12-17T16:00Z"))
        with self.assertRaises(ValueError):verify_target(s,pd.Timestamp("2026-12-18T02:00Z"))

def main():
    root=Path("reports");out=root/"live_integrated_shadow";out.mkdir(parents=True,exist_ok=True)
    ready=root/"live_input_readiness";ex=root/"live_player_exact";dr=root/"drive_transition_research"
    paths=[ready/"retrieved_schedule.parquet",ready/"upcoming_games.csv",root/"live_score_shadow/report.json",ex/"report.json",
      ex/"usage.parquet",ex/"efficiency.parquet",ex/"touchdowns.parquet",ex/"ppr_points.parquet",
      dr/"joint_snap_transitions.parquet",dr/"observed_drive_intervals.parquet",dr/"prestart_scoring.csv",
      root/"play_outcome_research/observed_outcome_transitions.parquet",root/"path_actor_pilot/retrieved_receiver_marks.parquet",
      root/"feature_family_ablation/retrieved_schedule.parquet",root/"ppr_research/ppr_source.parquet",root/"path_full_ppr/retrieved_scoring_marks.parquet"]
    fresh=pd.read_parquet(paths[0]);ids=set(pd.read_csv(paths[1]).game_id)
    score=json.loads(paths[2].read_text());exact=json.loads(paths[3].read_text())
    target=fresh.loc[fresh.game_id.isin(ids)].copy()
    verify_target(target,pd.Timestamp.now(tz="UTC"))
    anchors=pd.DataFrame(score["games"])[["game_id","regulation_home","regulation_away"]].rename(columns={"regulation_home":"ph","regulation_away":"pa"})
    target=target.merge(anchors,on="game_id",validate="one_to_one")
    if len(target)!=len(ids) or exact["games"]!=len(ids):raise ValueError("Slate mismatch")
    u,e,td,b,p,d=[pd.read_parquet(f) for f in paths[4:10]]
    pre=pd.read_csv(paths[10]);raw,receiver,s,box,marks=[pd.read_parquet(f) for f in paths[11:]]
    if set(b.game_id)!=ids:raise ValueError("Player slate mismatch")
    s=pd.concat([s.loc[~s.game_id.isin(ids)],target[s.columns.intersection(target.columns)]],ignore_index=True)
    s["kickoff"]=kickoff_utc(s)
    if s.kickoff.isna().any() or s.game_id.duplicated().any():raise ValueError("Bad schedule")
    raw=raw.merge(receiver,on=["game_id","play_id"],how="left",indicator=True,validate="one_to_one")
    if not raw._merge.eq("both").all():raise ValueError("Missing receiver marks")
    p=link(p,raw.drop(columns="_merge"))
    box=box.merge(marks,on=KEY,validate="one_to_one")
    if len(box)!=len(marks):raise ValueError("Scoring mark alignment")
    for (yr,wk),q in target.groupby(["season","week"]):
        prior=set(release_history(s,yr,wk))
        if not prior<=set(box.game_id):raise ValueError("Missing prior residual games")
    a,x,g,source=run(target,s,p,d,pre,u,e,td,b,box,out)
    verify_target(target,pd.Timestamp.now(tz="UTC"))
    if len(a)!=len(ids) or len(x)!=len(b):raise ValueError("Output coverage mismatch")
    a.to_csv(out/"path_audit.csv",index=False);x.to_parquet(out/"player_distributions.parquet",index=False)
    report=dict(mode="prospective_integrated_shadow",publication_allowed=False,season=exact["season"],week=exact["week"],
      generated_at=pd.Timestamp.now(tz="UTC").isoformat(),games=len(a),players=len(x),attempted=int(a.attempts.sum()),valid=int(a.valid.sum()),
      mean_seconds=float(a.seconds.mean()),mean_effective_paths=float(a.effective_paths.mean()),td_geometry_mismatch=int(a.td_geometry_mismatch.sum()),
      unsupported_off_td=int(a.unsupported_off_td.sum()),unsupported_fumbles=int(a.unsupported_fumbles.sum()),score_scenarios=g,source=source,
      sha256={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in paths},
      limitations=["Phase36 frozen regulation paths, prior four-week donor fold, exact player and score shadow anchors. No verified injury/active lineup inputs.",
      "Joint path score probabilities are regulation only and not the selected empirical final score forecast. No OT player credits. Modeled fumbles and unsupported scoring marks remain.",
      "No target actuals, no production publication. Paths are correlated stat summaries, not chronological play logs. Prospective accuracy not yet measured."])
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("LIVE_INTEGRATED_SHADOW",json.dumps({k:v for k,v in report.items() if k not in ("sha256","source","limitations","score_scenarios")}),flush=True)
if __name__=="__main__":
    import sys
    if "--self-test" in sys.argv:unittest.main(argv=[sys.argv[0]])
    else:main()
