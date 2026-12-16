"""Clock-feasible drive simulation: preserve urgency in donor backoffs.
Reuses Phase 14 observed transitions and sampled historical starts.
No synthetic scoring events, no forced successful path. Conditional drive test.
"""
from pathlib import Path
import json,time,unittest,hashlib
import numpy as np
import pandas as pd
from chronology_audit import kickoff_utc
from team_play_policy_research import release_history
from drive_transition_research import N,DONOR,OUT,choose_starts,crps,rng_for,Index,Pools,drive_analog,sequential

STRIDE=2048
def keys(d,t,f,m,c,h,ot,dt):
    d=np.asarray(d,int)-1;h=np.asarray(h,int)-1
    time=np.digitize(c,[6,16,31,61,121,301,901])
    lead=np.digitize(m,[-14,-7,-3,0,1,4,8,15])
    sign=np.digitize(m,[0,1])
    dist=np.digitize(t,[3,6,10,16])
    zone=np.digitize(f,[6,11,21,41,61,81,96])
    # Retain time and score direction even if detailed field bins are sparse.
    broad=d*2+h
    clock=broad*8+time
    urgent=clock*3+sign
    context=urgent*5+dist
    field=context*8+zone
    full=field*9+lead
    timeouts=full*16+np.asarray(ot,int)*4+np.asarray(dt,int)
    return [broad,clock,urgent,context,field,full,timeouts]

class FeasibleIndex:
    def __init__(self,key,required):
        key=np.asarray(key,np.int64);required=np.asarray(required,np.int64)
        if (required<0).any() or (required>=STRIDE).any():raise ValueError("Invalid required seconds")
        packed=key*STRIDE+required
        self.order=np.argsort(packed,kind="stable");self.packed=packed[self.order]
    def sample(self,key,clock,rng):
        k=np.asarray(key,np.int64)*STRIDE
        c=np.asarray(clock,np.int64)
        lo=np.searchsorted(self.packed,k,side="left")
        hi=np.searchsorted(self.packed,k+c,side="right")
        count=hi-lo
        ix=np.minimum(lo+np.floor(rng.random(len(k))*np.maximum(count,1)).astype(int),len(self.order)-1)
        return self.order[ix],count

class ClockPools:
    def __init__(self,p,clubs,kind):
        self.kind=kind
        self.halfend=p.half_end.to_numpy(bool)
        gap=p.gap.to_numpy(int)
        required=gap.copy()
        # A continuing action must leave time for the next eligible action.
        if kind=="snap":required+=~p.terminal.to_numpy(bool)
        # For half-ending donors, require the full observed interval to fit;
        # the residual clock is charged to the half-ending event. This is a
        # modeling approximation, not verified snap-to-score timing.
        q=keys(p.down,p.ydstogo,p.yardline_100,p.score_differential,p.half_seconds_remaining,p.half,p.posteam_timeouts_remaining,p.defteam_timeouts_remaining)
        self.indices=[FeasibleIndex(k,required) for k in q]
        self.off=FeasibleIndex(q[5]*64+p.team.map(clubs).to_numpy(int),required)
        self.de=FeasibleIndex(q[5]*64+p.opponent_team.map(clubs).to_numpy(int),required)
        # No half-end donors in broad fallback when there is a finer clock
        # pool; level diagnostics quantify how often broad support is needed.
    def draw(self,d,t,f,m,c,h,ot,dt,off,de,rng,adjust):
        q=keys(d,t,f,m,c,h,ot,dt)
        v,n=self.indices[0].sample(q[0],c,rng)
        level=np.where(n>0,0,-1)
        for i,ind in enumerate(self.indices[1:],1):
            ix,num=ind.sample(q[i],c,rng)
            # Select any available clock-specific donors over broad fallback.
            # Finer cells require support, except when no donor exists.
            use=(num>0)&((i==1)|(num>=12)|(level<0))
            v=np.where(use,ix,v);level=np.where(use,i,level)
        if adjust:
            o,on=self.off.sample(q[5]*64+off,c,rng);a,an=self.de.sample(q[5]*64+de,c,rng)
            # Team corrections use observed support only. Never allow a team
            # donor to replace a timeout-specific selected state.
            ow=on/(on+50.);aw=an/(an+50.) if adjust==2 else np.zeros_like(ow)
            u=rng.random(len(v));eligible=(level>=2)&(level<6)
            v=np.where(eligible&(u<ow/(1+aw)),o,v)
            v=np.where(eligible&(u>=ow/(1+aw))&(u<(ow+aw)/(1+aw)),a,v)
        return v,level

def arrays(r,n):
    d,t,f,m,c,h=[np.full(n,getattr(r,k),int) for k in ("down","ydstogo","yardline_100","score_differential","half_seconds_remaining","half")]
    ot=np.full(n,r.posteam_timeouts_remaining,int);dt=np.full(n,r.defteam_timeouts_remaining,int)
    return d,t,f,m,c,h,ot,dt

def feasible_analog(r,a,pool,clubs,adjust):
    rng=rng_for(r,"clock_analog");d,t,f,m,c,h,ot,dt=arrays(r,N)
    ix,l=pool.draw(d,t,f,m,c,h,ot,dt,np.full(N,clubs[r.team]),np.full(N,clubs[r.opponent_team]),rng,adjust)
    valid=l>=0
    out=a[ix,:len(OUT)].copy()
    end=a[ix,len(OUT)].astype(bool)
    out[end,2]=c[end]
    if (out[valid,2]>c[valid]).any():raise ValueError("Infeasible analog")
    return out[valid],dict(invalid=float((~valid).mean()),rejection=0.,broad=float((l==0).mean()),halfend=float(end[valid].mean()) if valid.any() else 0.)

def feasible_snap(r,a,pool,clubs,adjust):
    rng=rng_for(r,"clock_snap");d,t,f,m,c,h,ot,dt=arrays(r,N)
    off=np.full(N,clubs[r.team]);de=np.full(N,clubs[r.opponent_team])
    alive=np.ones(N,bool);bad=np.zeros(N,bool);ended=np.zeros(N,bool)
    out=np.zeros((N,len(OUT)));draws=rejects=broad=0
    for step in range(64):
        j=np.flatnonzero(alive)
        if not len(j):break
        # Still reject incompatible football/timeout transitions. Increased
        # retries are a candidate; failure is recorded, never imputed.
        for attempt in range(48):
            if not len(j):break
            ix,l=pool.draw(d[j],t[j],f[j],m[j],c[j],h[j],ot[j],dt[j],off[j],de[j],rng,adjust)
            v=a[ix];action,y,own,opp,gap,terminal,half_end,switch,fd,nd,line,clean,od,dd,huddle=v.T
            terminal=terminal.astype(bool);clean=clean.astype(bool);half_end=half_end.astype(bool)
            nf=np.where(clean,f[j]-y,f[j]+fd)
            first=np.where(clean,y>=t[j],nd==1)
            newd=np.where(clean,np.where(first,1,d[j]+1),nd)
            newt=np.where(first,np.minimum(10,nf),np.where(clean,t[j]-y,t[j]+fd+line))
            no=ot[j]+od;nt=dt[j]+dd
            valid=(l>=0)&(terminal|((nf>=1)&(nf<=99)&(newd>=1)&(newd<=4)&(newt>=1)&(newt<=nf)&(no>=0)&(no<=3)&(nt>=0)&(nt<=3)))
            valid &= (gap<=c[j])&(terminal|(gap<c[j]))
            # Ordinary terminal scoring and special-teams marks remain joint
            # empirical events, not an explicit TD/FG legality engine.
            draws+=len(j);rejects+=int((~valid).sum());broad+=int((l==0).sum())
            if valid.any():
                k=j[valid];end=terminal[valid];he=half_end[valid]
                elapsed=np.where(he,c[k],gap[valid]).astype(int)
                out[k,0]+=own[valid];out[k,1]+=opp[valid];out[k,2]+=elapsed
                out[k,3]+=action[valid]<2;out[k,4]+=action[valid]==0;out[k,5]+=action[valid]==1;out[k,6]+=huddle[valid]
                m[k]+=(own[valid]-opp[valid]).astype(int);c[k]-=elapsed
                ended[k]|=he
                keep=~end;kk=k[keep]
                d[kk]=newd[valid][keep].astype(int);t[kk]=newt[valid][keep].astype(int);f[kk]=nf[valid][keep].astype(int)
                ot[kk]=no[valid][keep].astype(int);dt[kk]=nt[valid][keep].astype(int)
                alive[k[~keep]]=False
            j=j[~valid]
        if len(j):bad[j]=True;alive[j]=False
    bad|=alive
    if (out[:,2]>r.half_seconds_remaining).any():raise ValueError("Clock overrun")
    np.testing.assert_array_equal(out[:,3],out[:,4]+out[:,5])
    return out[~bad],dict(invalid=float(bad.mean()),rejection=rejects/max(draws,1),broad=broad/max(draws,1),halfend=float(ended[~bad].mean()) if (~bad).any() else 0.)

def urgency(r):
    return ("late_trailing" if r.score_differential<0 else "late_leading" if r.score_differential>0 else "late_tied") if r.half==2 and r.half_seconds_remaining<=300 else "other"

def evaluate(p,d,s,out):
    clubs={v:i for i,v in enumerate(sorted(set(p.team)|set(p.opponent_team)))}
    starts=choose_starts(d.loc[d.season.ge(2017)]).copy();starts["refit_week"]=((starts.week-1)//4)*4+1
    frames=[]
    for (yr,wk),q in starts.groupby(["season","refit_week"],sort=True):
        tick=time.perf_counter();ids=set(release_history(s,yr,wk))
        if ids&set(q.game_id):raise ValueError("Leakage")
        h=p.loc[p.game_id.isin(ids)&~p.block_bad].copy();hd=d.loc[d.game_id.isin(ids)&~d.bad].copy()
        snap=ClockPools(h,clubs,"snap");analog=ClockPools(hd,clubs,"drive")
        a=h[DONOR].fillna(0).to_numpy(float);b=hd[OUT+["half_end"]].to_numpy(float)
        rows=[]
        for r in q.itertuples(index=False):
            actual=np.array([getattr(r,k) for k in OUT],float)
            for label,pool,arr,adj,fn in [("feasible_analog",analog,b,0,feasible_analog),("feasible_snap",snap,a,0,feasible_snap),("feasible_team",snap,a,1,feasible_snap),("feasible_matchup",snap,a,2,feasible_snap)]:
                x,diag=fn(r,arr,pool,clubs,adj)
                row=dict(game_id=r.game_id,block=int(r.block),season=int(yr),week=int(r.week),team=r.team,model=label,urgency=urgency(r),paths=len(x),eligible=int(len(x)>=.95*N),**diag)
                for i,k in enumerate(OUT):
                    row[k+"_actual"]=actual[i]
                    row[k+"_crps"]=crps(x[:,i],actual[i]) if len(x)>=.95*N else np.nan
                    row[k+"_pred"]=float(x[:,i].mean()) if len(x)>=.95*N else np.nan
                row["score_brier"]=float((np.mean(x[:,0]>0)-(actual[0]>0))**2) if len(x)>=.95*N else np.nan
                rows.append(row)
        f=pd.DataFrame(rows);frames.append(f);f.to_parquet(out/f"fold_{yr}_{wk:02d}.parquet",index=False)
        print("CLOCK_FEASIBLE_FOLD",json.dumps(dict(season=int(yr),week=int(wk),starts=len(q),coverage=f.groupby("model").eligible.mean().to_dict(),seconds=time.perf_counter()-tick)),flush=True)
    return pd.concat(frames,ignore_index=True)

def summarize(x,old):
    rows=[];pairs=[]
    for window,a in (("2017_24",x.loc[x.season.between(2017,2024)]),("2025",x.loc[x.season.eq(2025)]),("2026",x.loc[x.season.eq(2026)])):
        for segment in ("all","late_leading","late_trailing","late_tied","other"):
            z=a if segment=="all" else a.loc[a.urgency.eq(segment)]
            for model,g in z.groupby("model"):
                e=g.loc[g.eligible.eq(1)]
                row=dict(window=window,segment=segment,model=model,starts=len(g),eligible=len(e),coverage=float(g.eligible.mean()),invalid=float(g.invalid.mean()),broad=float(g.broad.mean()),rejection=float(g.rejection.mean()))
                for k in [c for c in g if c.endswith(("_crps","_pred","_actual")) or c=="score_brier"]:
                    row[k]=float(e[k].mean()) if len(e) else None
                rows.append(row)
                if model=="feasible_analog":continue
                for base in ("feasible_analog","legacy_team"):
                    control=z.loc[z.model.eq(base)&z.eligible.eq(1)] if base=="feasible_analog" else old.loc[old.model.eq("snap_team")]
                    j=e.merge(control[["game_id","block","own_crps"]].rename(columns={"own_crps":"baseline"}),on=["game_id","block"],validate="one_to_one")
                    if j.empty:continue
                    j["delta"]=j.own_crps-j.baseline
                    v=j.groupby("game_id")["delta"].agg(["sum","size"])
                    ix=np.random.default_rng(42).integers(len(v),size=(500,len(v)))
                    boot=v["sum"].to_numpy()[ix].sum(axis=1)/v["size"].to_numpy()[ix].sum(axis=1)
                    pairs.append(dict(window=window,segment=segment,model=model,base=base,n=len(j),own_crps=float(j.own_crps.mean()),baseline=float(j.baseline.mean()),delta=float(j.delta.mean()),ci=np.quantile(boot,[.025,.975]).tolist()))
    return rows,pairs

class Tests(unittest.TestCase):
    def test_feasible_index(self):
        i=FeasibleIndex([1,1,1,2],[0,10,20,1])
        v,n=i.sample([1,1,2,3],[5,15,0,100],np.random.default_rng(1))
        np.testing.assert_array_equal(n,[1,2,0,0]);self.assertEqual(v[0],0)
    def test_end_half(self):
        from types import SimpleNamespace
        r=SimpleNamespace(game_id="g",block=1,down=1,ydstogo=10,yardline_100=80,score_differential=7,half_seconds_remaining=20,half=2,team="A",opponent_team="B",posteam_timeouts_remaining=3,defteam_timeouts_remaining=3)
        p=pd.DataFrame([vars(r)]*25).assign(gap=10,half_end=True,terminal=True)
        pool=ClockPools(p,{"A":0,"B":1},"snap")
        a=np.tile([1,0,0,0,10,1,1,0,0,0,0,0,0,0,0],(25,1))
        x,diag=feasible_snap(r,a,pool,{"A":0,"B":1},0)
        self.assertEqual(len(x),N);np.testing.assert_array_equal(x[:,2],20);np.testing.assert_array_equal(x[:,0],0)
    def test_summary(self):
        a=pd.DataFrame([dict(game_id="g",block=1,season=2026,model=m,urgency="other",eligible=1,invalid=0.,broad=0.,rejection=0.,own_crps=l) for m,l in [("feasible_analog",1.),("feasible_team",.9)]])
        old=a.iloc[[1]].assign(model="snap_team")
        r,p=summarize(a,old);self.assertTrue(any(x["base"]=="feasible_analog" and abs(x["delta"]+.1)<1e-9 for x in p))

def main():
    root=Path("reports");src=root/"drive_transition_research";out=root/"clock_feasible_drive";out.mkdir(parents=True,exist_ok=True)
    files=[src/"joint_snap_transitions.parquet",src/"observed_drive_intervals.parquet",src/"drive_scores.parquet",root/"feature_family_ablation/retrieved_schedule.parquet"]
    p,d,old,s=[pd.read_parquet(f) for f in files];s["kickoff"]=kickoff_utc(s)
    x=evaluate(p,d,s,out)
    if x[["game_id","block"]].drop_duplicates().shape[0]!=10364:raise ValueError("Changed historical starts")
    x.to_parquet(out/"drive_scores.parquet",index=False)
    r,pairs=summarize(x,old)
    pd.DataFrame(r).to_csv(out/"coverage_and_accuracy.csv",index=False);pd.DataFrame(pairs).to_csv(out/"paired_comparisons.csv",index=False)
    report=dict(results=r,paired=pairs,sha256={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
      limitations=["Conditional historical starts, four-week prior-only folds, 128 paths, not full-game forecasts. Same start sample as Phase 14. Per-model coverage and pairwise matched comparisons are distinct; do not compare unpaired accuracy.",
       "Time-feasible sampling filters by observed gap; half-end donor duration extended to current remaining clock only when original gap fits. This assumes no intervening eligible action and can distort terminal event probabilities. Not exact play-duration or special-teams rules.",
       "Fixed finer clock bins, score direction, distance, field, timeout budget and support-based team mixtures are experimental. Rejections for incompatible state remain, no synthetic fallback score. Broad fallback frequency measured. No prospective holdout or production change."])
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("CLOCK_FEASIBLE_RESULTS",json.dumps(r),flush=True)
    print("CLOCK_FEASIBLE_PAIRS",json.dumps(pairs),flush=True)
if __name__=="__main__":
    import sys
    if "--self-test" in sys.argv:unittest.main(argv=[sys.argv[0]])
    else:main()
