"""Export the frozen, prior-only empirical snap kernel and player role maps.

Run from an audit checkout with archived artifacts restored under reports/.
The export contains no target-game actuals, no predetermined path or final score.
"""
import argparse,json,zlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from chronology_audit import kickoff_utc
from team_play_policy_research import release_history
from free_game_research import bridge,make_pool
from clock_feasible_drive import keys
from conserved_player_counts import prepare,team_setup
from path_actor_pilot import link
from path_full_ppr import TurnoverObserver

def dump(p,obj):
    p.write_text(json.dumps(obj,separators=(",",":"),allow_nan=False)+"\n")

def score_calibration(score,weights):
    # Maximum-entropy score-only approximation to the *joint* archived
    # weighted ensemble. Every selected path is still generated independently.
    features=np.column_stack([score/10.,score[:,0]>score[:,1],score[:,0]==score[:,1]])
    target=weights@features
    def objective(b):
        v=features@b;mx=v.max();p=np.exp(v-mx);total=p.sum();p/=total
        return float(mx+np.log(total/len(v))-target@b+1e-6*(b@b)),features.T@p-target+2e-6*b
    fit=minimize(objective,np.zeros(4),jac=True,method="L-BFGS-B",bounds=[(-10,10)]*4)
    assert fit.success
    v=features@fit.x;p=np.exp(v-v.max());p/=p.sum()
    assert np.max(np.abs(p@features-target))<.005
    return dict(coefficients=fit.x.tolist(),target_home_win=float(target[2]),target_tie=float(target[3]),ess=float(1/(len(p)*np.square(p).sum())),candidate_count=48)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",required=True)
    args=parser.parse_args();out=Path(args.out).resolve();out.mkdir(parents=True,exist_ok=True)
    root=Path("reports");ready=root/"live_input_readiness";ex=root/"return_role";dr=root/"drive_transition_research";payload=root/"prime_live_payload"
    manifest=json.loads((payload/"manifest.json").read_text());assert manifest["return_role_correction"]
    s=pd.read_parquet(root/"feature_family_ablation/retrieved_schedule.parquet")
    fresh=pd.read_parquet(ready/"retrieved_schedule.parquet")
    target=fresh.loc[fresh.game_id.isin([v["game_id"] for v in manifest["matchups"]])].copy();assert len(target)==manifest["games"]
    s=pd.concat([s.loc[~s.game_id.isin(target.game_id)],target[s.columns.intersection(target.columns)]],ignore_index=True);s["kickoff"]=kickoff_utc(s)
    p,d=[pd.read_parquet(dr/k) for k in ("joint_snap_transitions.parquet","observed_drive_intervals.parquet")];pre=pd.read_csv(dr/"prestart_scoring.csv")
    raw=pd.read_parquet(root/"play_outcome_research/observed_outcome_transitions.parquet")
    receiver=pd.read_parquet(root/"path_actor_pilot/retrieved_receiver_marks.parquet")
    raw=raw.merge(receiver,on=["game_id","play_id"],how="left",indicator=True,validate="one_to_one");assert raw._merge.eq("both").all()
    p=link(p,raw.drop(columns="_merge"));p,d,opens,truth,cols,source=bridge(p,d,s,pre)
    u,e,td=[pd.read_parquet(ex/(k+".parquet")) for k in ("usage","efficiency","touchdowns")]
    a,_=prepare(u.assign(actual=0.),td.assign(actual_td=0.),s);a=a.drop(columns="actual")
    groups={k:team_setup(v) for k,v in a.groupby(["game_id","side"],sort=False)}
    rg={k:v for k,v in e.groupby(["game_id","team"],sort=False)}
    clubs={k:i for i,k in enumerate(sorted(set(p.team)|set(p.opponent_team)))}
    games={}
    for (yr,wk),q in target.groupby(["season","week"]):
        fold=((wk-1)//4)*4+1;ids=set(release_history(s,yr,fold));assert not ids&set(target.game_id)
        train=p.loc[p.game_id.isin(ids)];assert set(train.game_id)==ids
        o=opens.loc[opens.game_id.isin(ids),[f"{k}_{h}" for k in cols for h in (1,2)]].to_numpy(float).reshape(-1,len(cols),2)
        pool,vals=make_pool(train,clubs,"snap");donor=train.loc[~train.bridge_bad];assert len(donor)==len(vals)
        k=keys(donor.down,donor.ydstogo,donor.yardline_100,donor.score_differential,donor.half_seconds_remaining,donor.half,donor.posteam_timeouts_remaining,donor.defteam_timeouts_remaining)
        required=donor.gap.to_numpy(int)+(~donor.half_end.to_numpy(bool)).astype(int)
        team=donor.team.map(clubs).to_numpy(int)
        base=donor.event.fillna(-2).to_numpy(int)//2
        fumble=donor.event.fillna(-2).to_numpy(int)%2==1
        off_td=donor.off_td.fillna(False).to_numpy(bool)
        target_mark=(donor.receiver_player_id.notna()&donor.receiver_player_id.astype("string").str.strip().ne("").fillna(False)).to_numpy(bool)
        finite_yards=np.isfinite(donor.yards.to_numpy(float))
        # Keep each observed transition intact. Keys [0..6] and required seconds
        # exactly mirror ClockPools. Remaining positions are DONOR+BRIDGE, then actor marks.
        rows=np.column_stack([*k,team,required,vals,base,off_td,fumble,target_mark,finite_yards]).astype(int)
        file=f"fold_{yr}_{fold:02d}.json"
        dump(out/file,dict(schema="prime-snap-kernel-v1",fold=[int(yr),int(fold)],donor_games=len(ids),
                           rows=rows.tolist(),openers=o.astype(int).transpose(0,2,1).tolist()))
        for r in q.itertuples(index=False):
            g=json.loads((payload/(r.game_id+".json")).read_text())
            teams=[r.home_team,r.away_team]
            names={(v["team"],v["player_id"]):v["name"] or v["player_id"] for v in g["fantasy"]}
            m=[groups[(r.game_id,k)] for k in ("home","away")];rates=[rg[(r.game_id,k)] for k in teams]
            obs=TurnoverObserver(donor,m,rates,zlib.crc32((r.game_id+"|actors").encode()),n=1,model="path_share")
            player_maps=[]
            for side in range(2):
                players=[dict(id=pid,name=names.get((teams[side],pid),pid if not pid.startswith("__") else "Unassigned player")) for pid in obs.players[side]]
                role={k:dict(indices=ix.tolist(),p=probs.tolist()) for k,(ix,probs) in obs.maps[side].items()}
                player_maps.append(dict(players=players,roles=role))
            with np.load(root/"return_role_paths"/(r.game_id+".npz"),allow_pickle=False) as z:
                rawscore=z["score"];calibration=score_calibration(rawscore,z["weights"]);rawref=dict(n=len(rawscore),score_mean=rawscore.mean(0).tolist(),score_sd=rawscore.std(0).tolist(),score_weighted_mean=(z["weights"]@rawscore).tolist())
            games[r.game_id]=dict(schema="prime-live-game-v1",game_id=r.game_id,forecast_generated_at=g["generated_at"],home_team=teams[0],away_team=teams[1],fold=file,clubs=[clubs[t] for t in teams],player_maps=player_maps,raw_reference=rawref,calibration=calibration)
    assert len(games)==manifest["games"]
    dump(out/"manifest.json",dict(schema="prime-live-sim-manifest-v1",forecast_generated_at=manifest["generated_at"],source_run=50146512030,games=games))
    print("LIVE_SIM_KERNEL",len(games),[(x.name,x.stat().st_size) for x in out.iterdir()],flush=True)
if __name__=="__main__":main()
