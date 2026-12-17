"""Reconstruct one representative path from each archived weighted ensemble.

Replay the exact same 10,000 vectorized draws and actor RNG streams. Record
only the selected path; assert full-array equality and its per-play ledger.
No target game observations are loaded. Regulation only.
"""
from pathlib import Path
import json,hashlib,zlib,unittest
import numpy as np
import pandas as pd
from chronology_audit import kickoff_utc
from team_play_policy_research import release_history
from free_game_research import bridge,make_pool
from conserved_player_counts import prepare,team_setup
from path_actor_pilot import link,IDX,STATS
from path_full_ppr import TurnoverObserver
from replay_engine import simulate_trace

ACTIONS=["dropback","rush","punt","field_goal","kneel","spike"]
KEY=["game_id","team","player_id"]

def pick(z):
    w=z["weights"];sc=z["score"];half=z["half"];fp=z["full_ppr"]
    if not np.isclose(w.sum(),1) or (w<0).any():raise ValueError("Invalid path weights")
    vals,inv=np.unique(sc,axis=0,return_inverse=True)
    mass=np.bincount(inv,weights=w,minlength=len(vals))
    mode=int(np.argmax(mass));ix=np.flatnonzero(inv==mode)
    # Select a central realized game within the modal score cell. Exact
    # sequences rarely repeat; path weight is not a sequence probability.
    a=np.column_stack([half, z["script"].reshape(len(sc),-1),fp])
    ww=w[ix]/mass[mode];mu=ww@a[ix];sd=np.sqrt(ww@np.square(a[ix]-mu))
    scale=np.maximum(sd,1.)
    distance=np.mean(np.square((a[ix]-mu)/scale),axis=1)
    ordered=ix[np.argsort(distance,kind="stable")]
    return ordered,float(mass[mode]),vals[mode].tolist()

def clock(half,remaining):
    q=(half-1)*2+(1 if remaining>900 else 2)
    seconds=int(remaining-900 if remaining>900 else remaining)
    return q,f"{seconds//60:02d}:{seconds%60:02d}"

class TraceObserver(TurnoverObserver):
    def __init__(self,*args,selected,**kwargs):
        super().__init__(*args,**kwargs)
        self.selected=int(selected);self.events=[];self.pending=[];self.pending_lost=[]
    def add(self,side,q,actor,field,v=1):
        super().add(side,q,actor,field,v)
        hit=np.flatnonzero(q==self.selected)
        if len(hit):
            values=np.broadcast_to(v,(len(q),))
            for i in hit:self.pending.append(dict(side=int(side),actor=self.players[side][int(actor[i])],stat=field,value=int(values[i])))
    def credit_fumble(self,side,path,actor,donor):
        super().credit_fumble(side,path,actor,donor)
        for i in np.flatnonzero((path==self.selected)&self.fumble[donor]):
            self.pending_lost.append(dict(side=int(side),actor=self.players[side][int(actor[i])],value=1))
    def trace_open(self,half,side,d,t,f,c,score,v):
        i=self.selected
        self.events.append(dict(kind="opening",half=half,clock_before=1800,clock_after=int(c[i]),side=int(side[i]),down=int(d[i]),distance=int(t[i]),field=int(f[i]),score_before=(score[i]-v[i,7:9].astype(int)).tolist(),score_after=score[i].tolist(),credits=[],lost=[]))
    def trace_step(self,q,side,k,half,c,d,t,f,score,own,opp,gap,end,flip,nd,nt,nf,term):
        hit=np.flatnonzero(q==self.selected)
        if not len(hit):return
        if len(hit)!=1:raise ValueError("Duplicate selected path in step")
        i=int(hit[0]);j=int(k[i]);s=int(side[i]);before=score[i].copy();after=before.copy()
        after[s]+=int(own[i]);after[1-s]+=int(opp[i])
        event=int(self.base[j]);action=int(self.action[j]);td=bool(self.td[j])
        y=self.y[j]
        if td and event in (0,1,4):y=f[i]
        self.events.append(dict(kind="transition",half=half,clock_before=int(c[i]),clock_after=int(0 if end[i] else c[i]-gap[i]),side=s,down=int(d[i]),distance=int(t[i]),field=int(f[i]),score_before=before.tolist(),score_after=after.tolist(),action=ACTIONS[action] if 0<=action<len(ACTIONS) else "other",event=event,yards=int(y) if np.isfinite(y) else None,offensive_td=td,fumble=bool(self.fumble[j]),terminal=bool(term[i]),half_end=bool(end[i]),switch=bool(flip[i]),next_side=None if end[i] else int(1-s if flip[i] else s),next_down=None if end[i] else int(nd[i]),next_distance=None if end[i] else int(nt[i]),next_field=None if end[i] else int(nf[i]),credits=self.pending,lost=self.pending_lost))
        self.pending=[];self.pending_lost=[]

def describe(e,names,teams):
    s=e["side"];team=teams[s]
    def actor(stat):
        p=next((v["actor"] for v in e["credits"] if v["stat"]==stat),None)
        return names.get((team,p),p if p and not p.startswith("__") else team+" (unassigned player)") if p else None
    if e["kind"]=="opening":
        msg=team+" begins the half at the sampled opening possession."
    else:
        event=e["event"];action=e["action"];y=e["yards"];qb=actor("attempts");rec=actor("targets");runner=actor("carries")
        gain=(" for "+str(y)+" yards") if y is not None else ""
        if action=="punt":msg=team+" punts; next possession state sampled."
        elif action=="field_goal":msg=team+" field-goal attempt."
        elif action=="kneel":msg=(runner or team)+" kneels"+gain+"."
        elif action=="spike":msg=(qb or team)+" spikes the ball."
        elif event==1:msg=(qb or team)+" completes a pass to "+(rec or "unassigned receiver")+gain+"."
        elif event==2:msg=(qb or team)+" throws incomplete"+(" toward "+rec if rec else "")+"."
        elif event==5:msg=(qb or team)+" throws an interception"+(" targeting "+rec if rec else "")+"."
        elif event==3:msg=team+" quarterback is sacked"+gain+"."
        elif event in (0,4):msg=(runner or team)+" runs"+gain+"."
        else:msg=team+" simulated transition; detailed action not modeled."
        if e["offensive_td"] and event in (0,1,4):msg+=" Touchdown."
        if e["fumble"]:msg+=" Lost-fumble mark."
    delta=np.array(e["score_after"])-np.array(e["score_before"])
    if delta.any():msg+=" Scoring bundle: "+", ".join(f"{teams[i]} +{int(v)}" for i,v in enumerate(delta) if v)+"."
    if e.get("half_end"):msg+=" End of half."
    return msg

def validate(events,z,i,teams):
    score=[0,0];last=None
    player_totals=[np.zeros_like(z["home_stats"][i]),np.zeros_like(z["away_stats"][i])]
    losses=[np.zeros_like(z["home_lost"][i]),np.zeros_like(z["away_lost"][i])]
    ids=[{pid:j for j,pid in enumerate(z[k+"_ids"].tolist())} for k in ("home","away")]
    halftime=None
    for e in events:
        assert e["score_before"]==score
        assert 0<=e["clock_after"]<=e["clock_before"]<=1800
        if last and e["kind"]=="transition":
            assert e["half"]==last["half"] and e["clock_before"]==last["clock_after"]
            if last["kind"]=="transition":
                assert (e["side"],e["down"],e["distance"],e["field"])==(last["next_side"],last["next_down"],last["next_distance"],last["next_field"])
            else:assert (e["side"],e["down"],e["distance"],e["field"])==(last["side"],last["down"],last["distance"],last["field"])
        if e["kind"]=="transition":
            assert 1<=e["down"]<=4 and 1<=e["distance"]<=e["field"]<=99
            if e["half_end"] and e["half"]==1:halftime=e["score_after"]
        for v in e["credits"]:player_totals[v["side"]][ids[v["side"]][v["actor"]],IDX[v["stat"]]]+=v["value"]
        for v in e["lost"]:losses[v["side"]][ids[v["side"]][v["actor"]]]+=v["value"]
        score=e["score_after"];last=e
    assert last["half"]==2 and last["clock_after"]==0
    np.testing.assert_array_equal(score,z["score"][i]);np.testing.assert_array_equal(halftime,z["half"][i])
    for side,k in enumerate(("home","away")):
        np.testing.assert_array_equal(player_totals[side],z[k+"_stats"][i]);np.testing.assert_array_equal(losses[side],z[k+"_lost"][i])

def geometry_ok(events):
    for e in events:
        if e["kind"]!="transition":continue
        y=e["yards"]
        if y is not None and (e["event"] in (0,1,3,4) or e["action"]=="kneel") and e["action"] in ("dropback","rush","kneel"):
            if not 0<=e["field"]-y<=100:return False
    return True

def main():
    root=Path("reports");out=root/"representative_replays";out.mkdir(parents=True,exist_ok=True)
    ready=root/"live_input_readiness";ex=root/"return_role";dr=root/"drive_transition_research";payload=root/"prime_live_payload";paths=root/"return_role_paths"
    manifest=json.loads((payload/"manifest.json").read_text());assert manifest["return_role_correction"] is True
    s=pd.read_parquet(root/"feature_family_ablation/retrieved_schedule.parquet")
    fresh=pd.read_parquet(ready/"retrieved_schedule.parquet");target=fresh.loc[fresh.game_id.isin([v["game_id"] for v in manifest["matchups"]])].copy()
    assert len(target)==manifest["games"]
    s=pd.concat([s.loc[~s.game_id.isin(target.game_id)],target[s.columns.intersection(target.columns)]],ignore_index=True);s["kickoff"]=kickoff_utc(s)
    p,d=[pd.read_parquet(dr/k) for k in ("joint_snap_transitions.parquet","observed_drive_intervals.parquet")];pre=pd.read_csv(dr/"prestart_scoring.csv")
    raw=pd.read_parquet(root/"play_outcome_research/observed_outcome_transitions.parquet");receiver=pd.read_parquet(root/"path_actor_pilot/retrieved_receiver_marks.parquet")
    raw=raw.merge(receiver,on=["game_id","play_id"],how="left",indicator=True,validate="one_to_one");assert raw._merge.eq("both").all()
    p=link(p,raw.drop(columns="_merge"));p,d,opens,truth,cols,source=bridge(p,d,s,pre)
    u,e,td=[pd.read_parquet(ex/(k+".parquet")) for k in ("usage","efficiency","touchdowns")]
    a,_=prepare(u.assign(actual=0.),td.assign(actual_td=0.),s);a=a.drop(columns="actual")
    groups={k:team_setup(v) for k,v in a.groupby(["game_id","side"],sort=False)}
    rg={k:v for k,v in e.groupby(["game_id","team"],sort=False)}
    clubs={k:i for i,k in enumerate(sorted(set(p.team)|set(p.opponent_team)))}
    results=[]
    for (yr,wk),q in target.groupby(["season","week"]):
        fold=((wk-1)//4)*4+1;ids=set(release_history(s,yr,fold));assert not ids&set(target.game_id)
        train=p.loc[p.game_id.isin(ids)];assert set(train.game_id)==ids
        o=opens.loc[opens.game_id.isin(ids),[f"{k}_{h}" for k in cols for h in (1,2)]].to_numpy(float).reshape(-1,len(cols),2)
        pool,vals=make_pool(train,clubs,"snap");donor=train.loc[~train.bridge_bad];assert len(donor)==len(vals)
        for r in q.itertuples(index=False):
            g=json.loads((payload/(r.game_id+".json")).read_text())
            teams=[r.home_team,r.away_team];names={(v["team"],v["player_id"]):v["name"] or v["player_id"] for v in g["fantasy"]}
            with np.load(paths/(r.game_id+".npz"),allow_pickle=False) as z:
                candidates,mass,modal=pick(z)
                m=[groups[(r.game_id,k)] for k in ("home","away")];rates=[rg[(r.game_id,k)] for k in teams]
                for attempt,ix in enumerate(candidates[:20],1):
                    selected=int(z["path_index"][ix])
                    obs=TraceObserver(donor,m,rates,zlib.crc32((r.game_id+"|actors").encode()),n=10000,model="path_share",selected=selected)
                    sc,half,script,di=simulate_trace(r,o,pool,vals,clubs,"snap",1,n=10000,observer=obs)
                    np.testing.assert_array_equal(np.flatnonzero(obs.keep),z["path_index"]);np.testing.assert_array_equal(sc,z["score"]);np.testing.assert_array_equal(half,z["half"]);np.testing.assert_array_equal(script,z["script"])
                    for side,k in enumerate(("home","away")):
                        np.testing.assert_array_equal(obs.arr[side][ix],z[k+"_stats"][ix]);np.testing.assert_array_equal(obs.lost[side][ix],z[k+"_lost"][ix])
                    validate(obs.events,z,ix,teams)
                    if geometry_ok(obs.events):break
                else:raise ValueError("No geometrically displayable path in first 20 modal-score candidates")
                for n,ev in enumerate(obs.events):
                    ev["index"]=n;ev["quarter"],ev["clock"]=clock(ev["half"],ev["clock_before"]);ev["text"]=describe(ev,names,teams)
                    for credit in ev["credits"]:credit["name"]=names.get((teams[credit["side"]],credit["actor"]),credit["actor"] if not credit["actor"].startswith("__") else "Unassigned player")
                result=dict(schema="prime-replay-v1",game_id=r.game_id,home_team=teams[0],away_team=teams[1],forecast_generated_at=g["generated_at"],forecast_source_run=50146512030,scope="regulation_only",selection="Weighted modal regulation score; central realized path with displayable credited gains within score cell",modal_score=modal,modal_score_probability=mass,path_index=selected,geometry_candidates_checked=attempt,valid_paths=len(sc),halftime=z["half"][ix].tolist(),final_score=z["score"][ix].tolist(),events=obs.events,limitations=["Simulated transition replay, not actual game footage or a literal prediction of every snap.","Special teams, penalties and scoring may be bundled into transitions; field resets use empirical next states. Unassigned actors stay unassigned.","Regulation only, no overtime; player availability unverified."])
                (out/(r.game_id+".json")).write_text(json.dumps(result,allow_nan=False,separators=(",",":"))+"\n")
                results.append(dict(game_id=r.game_id,events=len(obs.events),geometry_candidates_checked=attempt,score=modal,modal_score_probability=mass,path_index=selected))
    assert len(results)==manifest["games"]
    (out/"manifest.json").write_text(json.dumps(dict(schema="prime-replay-v1",source_run=50146512030,forecast_generated_at=manifest["generated_at"],games=results),indent=2)+"\n")
    print("REPRESENTATIVE_REPLAY",json.dumps(results),flush=True)

if __name__=="__main__":main()
