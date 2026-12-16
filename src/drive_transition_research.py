"""Conditional drive experiment: whole-drive analog vs sequential joint transitions.
Pinned actual pre-drive states, prior-only observed joint marks, 128 paths/start.
No original called concepts, no independent sampling of inconsistent outcomes.
Research drive intervals (through next eligible action), not official TOP.
"""
from pathlib import Path
import json,hashlib,time,zlib,unittest
import numpy as np
import pandas as pd
import nflreadpy as nfl
from data_contract import normalize_teams
from football_drive_audit import scoring_ledger,COLS as LEDGER_COLS
from nfl_edge import configure_cache
from chronology_audit import kickoff_utc
from team_play_policy_research import release_history

N=128
# Fixed state buckets are candidates, not assigned team tendencies.
def state_keys(d,t,f,m,c,h):
    d=np.asarray(d,dtype=np.int64);h=np.asarray(h,dtype=np.int64)
    db=np.digitize(t,[3,6,10,16])
    fb=np.digitize(f,[6,11,21,41,61,81,96])
    mb=np.digitize(m,[-14,-7,-3,0,1,4,8,15])
    cb=np.digitize(c,[31,121,301,901])
    b=(d-1)*5+db
    zone=b*8+fb
    full=(((zone*9+mb)*5+cb)*2+(h-1)).astype(np.int64)
    return b,zone,full

def add_marks(p,raw,s):
    p=p.sort_values(["game_id","play_id"]).reset_index(drop=True).copy()
    r=raw.loc[raw.game_id.isin(p.game_id)&raw.qtr.between(1,4)].copy()
    r=scoring_ledger(r).sort_values(["game_id","play_id"])
    if (r.unknown_score_flag|r.negative_delta).any():raise ValueError("Unknown/negative scoring event")
    r["half"]=np.where(r.qtr.le(2),1,2)
    p["home_mark"]=0;p["away_mark"]=0
    missing=[];sums=[]
    for (gid,half),g in p.groupby(["game_id","half"],sort=False):
        e=r.loc[r.game_id.eq(gid)&r.half.eq(half)&r.scoring_event]
        ids=g.play_id.to_numpy()
        ix=np.searchsorted(ids,e.play_id.to_numpy(),side="right")-1
        before=ix<0
        missing.append(dict(game_id=gid,half=int(half),events=int(before.sum()),home=int(e.loc[before,"home_delta"].sum()),away=int(e.loc[before,"away_delta"].sum())))
        for side in ("home","away"):
            v=np.bincount(ix[~before],weights=e.loc[~before,side+"_delta"].fillna(0).to_numpy(),minlength=len(g)).astype(int)
            p.loc[g.index,side+"_mark"]=v
        sums.append(dict(game_id=gid,half=int(half),home=int(e.home_delta.sum()),away=int(e.away_delta.sum())))
    before=pd.DataFrame(missing);truth=pd.DataFrame(sums)
    chk=p.groupby(["game_id","half"])[["home_mark","away_mark"]].sum().reset_index().merge(before,on=["game_id","half"],validate="one_to_one").merge(truth,on=["game_id","half"],suffixes=("_before","_truth"),validate="one_to_one")
    for side in ("home","away"):
        if not (chk[side+"_mark"]+chk[side+"_before"]).eq(chk[side+"_truth"]).all():raise ValueError("Score marks fail reconciliation")
    source=r.groupby("game_id")[["home_delta","away_delta"]].sum().sort_index()
    allocated=chk.groupby("game_id")[["home_truth","away_truth"]].sum().sort_index()
    if not source.index.equals(allocated.index):raise ValueError("Missing regulation ledger games")
    np.testing.assert_array_equal(source.to_numpy(),allocated.to_numpy())
    p=p.merge(s[["game_id","home_team","away_team"]],on="game_id",validate="many_to_one")
    p=normalize_teams(p)
    if not (p.team.eq(p.home_team)|p.team.eq(p.away_team)).all():raise ValueError("Team alignment")
    home=p.team.eq(p.home_team)
    p["own"]=np.where(home,p.home_mark,p.away_mark);p["opp"]=np.where(home,p.away_mark,p.home_mark)
    # Consecutive eligible actions in fixed drive, same offense and half.
    group=p.groupby("game_id",sort=False)
    prev=group[["half","team","fixed_drive"]].shift(1)
    start=~(p.half.eq(prev.half)&p.team.eq(prev.team)&p.fixed_drive.notna()&p.fixed_drive.eq(prev.fixed_drive))
    p["block"]=start.groupby(p.game_id).cumsum().astype(int)
    nxt=p.groupby("game_id",sort=False)[["half","team","block","half_seconds_remaining","yardline_100","down","ydstogo","posteam_timeouts_remaining","defteam_timeouts_remaining"]].shift(-1)
    samehalf=p.half.eq(nxt.half)
    p["terminal"]=~p.block.eq(nxt.block)
    p["half_end"]=~samehalf
    p["switch"]=samehalf&~p.team.eq(nxt.team)
    p["gap"]=(p.half_seconds_remaining-nxt.half_seconds_remaining).where(samehalf,p.half_seconds_remaining)
    p["field_delta"]=nxt.yardline_100-p.yardline_100
    p["next_down_obs"]=nxt.down
    p["line_delta"]=nxt.ydstogo-p.ydstogo-p.field_delta
    p["own_to_delta"]=nxt.posteam_timeouts_remaining-p.posteam_timeouts_remaining
    p["opp_to_delta"]=nxt.defteam_timeouts_remaining-p.defteam_timeouts_remaining
    p["scrim"]=p.action.lt(2).astype(int)
    p["drop"]=p.action.eq(0).astype(int);p["rush"]=p.action.eq(1).astype(int)
    p["huddle"]=p.no_huddle_obs.where(p.action.lt(2),0)
    # A donor with a clean observed transition must use football arithmetic.
    p["rule_clean"]=p.state_match&~p.terminal
    # Whole-drive label retained, but exclude bad-clock/unknown-drive samples
    # explicitly from both training and matched drive evaluation.
    p["bad"]=~p.gap.between(0,1800)|p.fixed_drive.isna()|p.huddle.isna()
    p["bad"] |= ~p.terminal&(~p.next_down_obs.isin([1,2,3,4])|p.field_delta.isna()|p.line_delta.isna())
    p["bad"] |= ~p.terminal&((p.own_to_delta>0)|(p.opp_to_delta>0))
    p["bad"] |= p.own_to_delta.isna()&~p.terminal | p.opp_to_delta.isna()&~p.terminal
    keys=["game_id","block"]
    first=p.groupby(keys,sort=False).head(1).copy()
    totals=p.groupby(keys,sort=False).agg(own=("own","sum"),opp=("opp","sum"),gap=("gap","sum"),snaps=("scrim","sum"),dropbacks=("drop","sum"),rushes=("rush","sum"),huddles=("huddle","sum"),bad=("bad","any"),actions=("action","size")).reset_index()
    last=p.groupby(keys,sort=False).tail(1)[keys+["half_end","switch"]]
    starts=first[keys+["season","week","team","opponent_team","half","down","ydstogo","yardline_100","score_differential","half_seconds_remaining","posteam_timeouts_remaining","defteam_timeouts_remaining"]].merge(totals,on=keys,validate="one_to_one").merge(last,on=keys,validate="one_to_one")
    starts["bad"] |= starts.half_seconds_remaining.le(0)|starts.gap.gt(starts.half_seconds_remaining)|~starts.posteam_timeouts_remaining.between(0,3)|~starts.defteam_timeouts_remaining.between(0,3)
    p=p.merge(starts[keys+["bad"]].rename(columns={"bad":"block_bad"}),on=keys,validate="many_to_one")
    audit=dict(games=int(p.game_id.nunique()),actions=len(p),blocks=len(starts),bad_blocks=int(starts.bad.sum()),prestart_events=int(before.events.sum()),prestart_home=int(before.home.sum()),prestart_away=int(before.away.sum()),marked_home=int(p.home_mark.sum()),marked_away=int(p.away_mark.sum()),reg_home=int(truth.home.sum()),reg_away=int(truth.away.sum()))
    return p,starts,before,audit

class Index:
    def __init__(self,key):
        key=np.asarray(key,np.int64)
        self.order=np.argsort(key,kind="stable")
        self.keys,self.start,self.count=np.unique(key[self.order],return_index=True,return_counts=True)
    def lookup(self,k):
        k=np.asarray(k,np.int64)
        idx=np.searchsorted(self.keys,k)
        safe=np.minimum(idx,len(self.keys)-1)
        valid=(idx<len(self.keys))&(self.keys[safe]==k)
        return self.start[safe],np.where(valid,self.count[safe],0)
    def sample(self,k,rng):
        start,n=self.lookup(k)
        v=self.order[start+np.floor(rng.random(len(n))*np.maximum(n,1)).astype(int)]
        return v,n

def columns_state(p):
    return state_keys(p.down,p.ydstogo,p.yardline_100,p.score_differential,p.half_seconds_remaining,p.half)

class Pools:
    def __init__(self,p,clubs,kind):
        self.clubs=clubs
        self.kind=kind
        b,z,f=columns_state(p)
        d=p.down.to_numpy(int)-1
        self.index=[Index(d),Index(b),Index(z),Index(f)]
        # Exact full-state team pools; shrink toward full league state instead
        # of replacing situational detail with coarse team averages.
        self.off=Index(f*64+p.team.map(clubs).to_numpy(int))
        self.de=Index(f*64+p.opponent_team.map(clubs).to_numpy(int))
    def draw(self,d,t,f,m,c,h,off,de,rng,adjust,ot=None,dt=None):
        b,z,full=state_keys(d,t,f,m,c,h)
        keys=[d-1,b,z,full]
        v,n=self.index[0].sample(keys[0],rng)
        if (n==0).any():raise ValueError("No same-down donors")
        for ind,k in zip(self.index[1:],keys[1:]):
            candidate,count=ind.sample(k,rng)
            use=count>=20
            v=np.where(use,candidate,v)
        if adjust:
            o,on=self.off.sample(full*64+off,rng)
            a,an=self.de.sample(full*64+de,rng)
            # Shrinkage candidates, not estimated team probabilities by hand:
            # observed conditional team donor distribution, support-based mass.
            ow=on/(on+50.)
            aw=an/(an+50.) if adjust==2 else np.zeros_like(ow)
            if self.kind=="drive":ow=on/(on+20.);aw=an/(an+20.) if adjust==2 else np.zeros_like(ow)
            u=rng.random(len(v));v=np.where(u<ow/(1+aw),o,v)
            v=np.where((u>=ow/(1+aw))&(u<(ow+aw)/(1+aw)),a,v)
        return v

def rng_for(r,label):
    return np.random.default_rng(zlib.crc32((str(r.game_id)+"|"+str(r.block)+"|"+label).encode()))

def drive_analog(r,p,pool,clubs,adjust):
    rng=rng_for(r,"analog")
    n=N
    d,t,f,m,c,h=[np.full(n,getattr(r,k),int) for k in ("down","ydstogo","yardline_100","score_differential","half_seconds_remaining","half")]
    o=np.full(n,clubs[r.team],int);a=np.full(n,clubs[r.opponent_team],int)
    ix=pool.draw(d,t,f,m,c,h,o,a,rng,adjust)
    vals=p[ix].copy()
    # Unconstrained analog is a diagnostic, not a playable drive; explicitly
    # report impossible elapsed duration rather than mask benchmark errors.
    invalid=vals[:,2]>c
    return vals,dict(invalid=float(invalid.mean()),censored=0.,rejection=0.,fallback=0.)

# Donor columns. Own/opp score includes conversion/return events between
# eligible actions; not the same as official offensive points per drive.
DONOR=["action","yards","own","opp","gap","terminal","half_end","switch","field_delta","next_down_obs","line_delta","rule_clean","own_to_delta","opp_to_delta","huddle"]
OUT=["own","opp","gap","snaps","dropbacks","rushes","huddles"]
def sequential(r,a,pool,clubs,adjust):
    rng=rng_for(r,"sequential")
    n=N
    d,t,f,m,c,h=[np.full(n,getattr(r,k),int) for k in ("down","ydstogo","yardline_100","score_differential","half_seconds_remaining","half")]
    ot=np.full(n,r.posteam_timeouts_remaining,int);dt=np.full(n,r.defteam_timeouts_remaining,int)
    off=np.full(n,clubs[r.team],int);de=np.full(n,clubs[r.opponent_team],int)
    alive=np.ones(n,bool);bad=np.zeros(n,bool);censored=np.zeros(n,bool);out=np.zeros((n,len(OUT)),float)
    rejects=draws=0;fallback=0
    for step in range(64):
        active=np.flatnonzero(alive)
        if not len(active):break
        pending=active.copy()
        for attempt in range(24):
            if not len(pending):break
            j=pending
            ix=pool.draw(d[j],t[j],f[j],m[j],c[j],h[j],off[j],de[j],rng,adjust)
            v=a[ix]
            action,y,own,opp,gap,terminal,half_end,switch,fd,nd,line,clean,od,dd,huddle=v.T
            terminal=terminal.astype(bool);clean=clean.astype(bool);half_end=half_end.astype(bool)
            scr=action<2
            # Recompute the clean transition rather than transplant donor
            # down/distance. Exceptions use observed displacement and
            # line-to-gain shift, bounded to physically legal states.
            nf=np.where(clean,f[j]-y,f[j]+fd)
            first=np.where(clean,y>=t[j],nd==1)
            newd=np.where(clean,np.where(first,1,d[j]+1),nd)
            newt=np.where(first,np.minimum(10,nf),np.where(clean,t[j]-y,t[j]+fd+line))
            no=ot[j]+od;ndt=dt[j]+dd
            valid=terminal|((nf>=1)&(nf<=99)&(newd>=1)&(newd<=4)&(newt>=1)&(newt<=nf)&(no>=0)&(no<=3)&(ndt>=0)&(ndt<=3))
            # Avoid transplanting non-half-ending transitions past the half.
            # If no compatible donor can be found, flag the path, do not
            # manufacture a terminal result or reassign points.
            valid &= np.where(half_end,gap>=c[j],gap<=c[j])
            valid &= terminal|((gap<c[j])|((gap==0)&(c[j]==0)))
            # Prevent end-zone scoring from mismatched ordinary gains:
            # actual offensive TD scoring marks can include returns, so
            # only constrain clean continuing plays; terminal marks are
            # still empirical outcomes, not a full rules engine.
            draws+=len(j);rejects+=int((~valid).sum())
            if valid.any():
                k=j[valid];vv=v[valid];end=terminal[valid];elapsed=np.minimum(gap[valid],c[k])
                out[k,0]+=own[valid];out[k,1]+=opp[valid];out[k,2]+=elapsed
                out[k,3]+=scr[valid];out[k,4]+=action[valid]==0;out[k,5]+=action[valid]==1;out[k,6]+=huddle[valid]
                m[k]+=(own[valid]-opp[valid]).astype(int);c[k]-=elapsed.astype(int)
                keep=~end
                if keep.any():
                    kk=k[keep];d[kk]=newd[valid][keep].astype(int);t[kk]=newt[valid][keep].astype(int);f[kk]=nf[valid][keep].astype(int)
                    ot[kk]=no[valid][keep].astype(int);dt[kk]=ndt[valid][keep].astype(int)
                alive[k[~keep]]=False
            pending=j[~valid]
        if len(pending):
            bad[pending]=True;alive[pending]=False
    bad|=alive
    # Keep failure flags explicit. Scores are graded only if >=95% paths
    # finish, and paired coverage is enforced across all model candidates.
    return out[~bad],dict(invalid=float(bad.mean()),censored=float(censored.mean()),rejection=rejects/max(draws,1),fallback=float(fallback))

def crps(x,y):
    x=np.sort(np.asarray(x,float));n=len(x)
    return float(np.abs(x-y).mean()-((2*np.arange(n)-n+1)@x)/(n*n))

def choose_starts(starts):
    a=starts.loc[~starts.bad].copy()
    # Deterministic, at most one drive per team/half/game, independent of
    # drive outcomes; stable CRC ordering. Explicit conditional start sample.
    a["rank"]=[zlib.crc32((str(g)+"|"+str(b)+"|drive-sample-v1").encode()) for g,b in zip(a.game_id,a.block)]
    return a.sort_values("rank").groupby(["game_id","team","half"],sort=False).head(1)

def evaluate(p,d,s,out):
    clubs={v:i for i,v in enumerate(sorted(set(p.team)|set(p.opponent_team)))}
    if len(clubs)>64:raise ValueError("Too many club identifiers")
    starts=choose_starts(d.loc[d.season.ge(2017)])
    starts["refit_week"]=((starts.week-1)//4)*4+1
    frames=[];coverage=[]
    for (yr,wk),q in starts.groupby(["season","refit_week"],sort=True):
        tick=time.perf_counter()
        ids=set(release_history(s,yr,wk))
        h=p.loc[p.game_id.isin(ids)&~p.block_bad].copy()
        hd=d.loc[d.game_id.isin(ids)&~d.bad].copy()
        if ids&set(q.game_id):raise ValueError("Leakage")
        pools=Pools(h,clubs,"snap");whole=Pools(hd,clubs,"drive")
        a=h[DONOR].fillna(0).to_numpy(float)
        b=hd[OUT].to_numpy(float)
        rows=[];checks=[]
        for r in q.itertuples(index=False):
            truth=np.array([getattr(r,k) for k in OUT],float)
            results=[]
            for label,adj in (("analog_league",0),("analog_team",1),("analog_matchup",2)):
                x,diag=drive_analog(r,b,whole,clubs,adj);results.append((label,x,diag))
            for label,adj in (("snap_league",0),("snap_team",1),("snap_matchup",2)):
                x,diag=sequential(r,a,pools,clubs,adj);results.append((label,x,diag))
            # Conditional scoring sample is common to all candidate models;
            # report coverage of excluded starts, not just successful paths.
            matched=all(len(x)>=.95*N for _,x,_ in results)
            for label,x,diag in results:
                checks.append(dict(game_id=r.game_id,block=int(r.block),season=int(yr),week=int(r.week),model=label,matched=int(matched),paths=len(x),**diag))
                if not matched:continue
                row=dict(game_id=r.game_id,block=int(r.block),season=int(yr),week=int(r.week),team=r.team,model=label,paths=len(x),
                         urgency="late_trailing" if r.half==2 and r.half_seconds_remaining<=300 and r.score_differential<0 else "late_leading" if r.half==2 and r.half_seconds_remaining<=300 and r.score_differential>0 else "other")
                for i,k in enumerate(OUT):
                    row[k+"_crps"]=crps(x[:,i],truth[i]);row[k+"_pred"]=float(x[:,i].mean());row[k+"_actual"]=float(truth[i])
                row["score_brier"]=float((np.mean(x[:,0]>0)-(truth[0]>0))**2)
                rows.append(row)
        z=pd.DataFrame(rows);v=pd.DataFrame(checks);frames.append(z);coverage.append(v)
        z.to_parquet(out/f"fold_{yr}_{wk:02d}.parquet",index=False);v.to_parquet(out/f"coverage_{yr}_{wk:02d}.parquet",index=False)
        print("DRIVE_TRANSITION_FOLD",json.dumps(dict(season=int(yr),week=int(wk),starts=len(q),matched=int(v.groupby(["game_id","block"]).matched.first().sum()),seconds=time.perf_counter()-tick)),flush=True)
    return pd.concat(frames,ignore_index=True),pd.concat(coverage,ignore_index=True)

def summarize(x,v):
    rows=[]
    for window,z,w in (("2017_24",x.loc[x.season.between(2017,2024)],v.loc[v.season.between(2017,2024)]),("2025",x.loc[x.season.eq(2025)],v.loc[v.season.eq(2025)]),("2026",x.loc[x.season.eq(2026)],v.loc[v.season.eq(2026)])):
        for model,g in z.groupby("model"):
            wv=w.loc[w.model.eq(model)]
            vals={k:float(g[k].mean()) for k in g if k.endswith(("_crps","_pred","_actual")) or k=="score_brier"}
            row=dict(window=window,model=model,n=len(g),starts=len(wv),matched_rate=float(wv.matched.mean()),invalid_rate=float(wv.invalid.mean()),rejection_rate=float(wv.rejection.mean()),**vals)
            # Paired bootstrap clustered by game for scoring CRPS.
            base=z.loc[z.model.eq("analog_league"),["game_id","block","own_crps"]].rename(columns={"own_crps":"base"})
            j=g.merge(base,on=["game_id","block"],validate="one_to_one")
            j["diff"]=j.own_crps-j.base
            q=j.groupby("game_id")["diff"].agg(["sum","size"])
            ix=np.random.default_rng(42).integers(len(q),size=(500,len(q)))
            row["own_delta95"]=np.quantile(q["sum"].to_numpy()[ix].sum(axis=1)/q["size"].to_numpy()[ix].sum(axis=1),[.025,.975]).tolist()
            rows.append(row)
    return rows

class Tests(unittest.TestCase):
    def test_keys(self):
        b,z,f=state_keys([1,1],[10,10],[80,80],[-7,7],[60,60],[2,2]);self.assertNotEqual(f[0],f[1]);self.assertEqual(b[0],b[1])
    def test_index(self):
        i=Index([1,1,4]);_,n=i.lookup([1,2,4]);np.testing.assert_array_equal(n,[2,0,1])
        v,n=i.sample([1,4],np.random.default_rng(2));self.assertIn(v[0],[0,1]);self.assertEqual(v[1],2)
    def test_crps(self):
        self.assertAlmostEqual(crps([0,2],1),.5)
    def test_summary(self):
        rows=[];coverage=[]
        for year in (2017,2025,2026):
            for model,loss in (("analog_league",1.),("snap_league",.75)):
                key=dict(game_id=str(year),block=1,season=year,model=model)
                rows.append(dict(**key,own_crps=loss))
                coverage.append(dict(**key,matched=1,invalid=0.,rejection=0.))
        a=summarize(pd.DataFrame(rows),pd.DataFrame(coverage))
        self.assertEqual(len(a),6)
        for row in a:
            expected=-.25 if row["model"]=="snap_league" else 0.
            np.testing.assert_allclose(row["own_delta95"],[expected,expected])
    def test_sequential(self):
        from types import SimpleNamespace
        r=SimpleNamespace(game_id="g",block=1,down=1,ydstogo=10,yardline_100=80,score_differential=0,half_seconds_remaining=1000,half=1,team="A",opponent_team="B",posteam_timeouts_remaining=3,defteam_timeouts_remaining=3)
        p=pd.DataFrame([vars(r)]*25)
        pool=Pools(p,{"A":0,"B":1},"snap")
        a=np.tile([2,0,0,0,10,1,0,1,0,0,0,0,0,0,0],(25,1))
        x,diag=sequential(r,a,pool,{"A":0,"B":1},0)
        self.assertEqual(len(x),N);np.testing.assert_array_equal(x[:,2],10);self.assertEqual(diag["invalid"],0)

def main():
    root=Path("reports");out=root/"drive_transition_research";out.mkdir(parents=True,exist_ok=True)
    src=root/"play_outcome_research/observed_outcome_transitions.parquet";schedule=root/"feature_family_ablation/retrieved_schedule.parquet"
    p=pd.read_parquet(src);s=pd.read_parquet(schedule);s["kickoff"]=kickoff_utc(s)
    if s.kickoff.isna().any() or s.game_id.duplicated().any():raise ValueError("Invalid schedule")
    configure_cache(Path(".nfl_cache"))
    rows=[];drives=[];audit=[];be=[]
    for yr,g in p.groupby("season",sort=True):
        raw=nfl.load_pbp([int(yr)]).select(LEDGER_COLS).to_pandas()
        z,d,b,a=add_marks(g,raw,s);a["season"]=int(yr);audit.append(a);rows.append(z);drives.append(d);be.append(b)
        (out/"source_progress.json").write_text(json.dumps(audit,indent=2)+"\n")
        print("DRIVE_TRANSITION_SOURCE",json.dumps(a),flush=True)
    p=pd.concat(rows,ignore_index=True);d=pd.concat(drives,ignore_index=True);before=pd.concat(be,ignore_index=True)
    d.to_parquet(out/"observed_drive_intervals.parquet",index=False)
    p[["game_id","block","season","week","team","opponent_team","half","down","ydstogo","yardline_100","score_differential","half_seconds_remaining","posteam_timeouts_remaining","defteam_timeouts_remaining","block_bad"]+DONOR].to_parquet(out/"joint_snap_transitions.parquet",index=False)
    before.to_csv(out/"prestart_scoring.csv",index=False)
    x,v=evaluate(p,d,s,out)
    if x.empty:raise ValueError("No matched drive simulations")
    x.to_parquet(out/"drive_scores.parquet",index=False);v.to_parquet(out/"path_coverage.parquet",index=False)
    r=summarize(x,v);pd.DataFrame(r).to_csv(out/"comparisons.csv",index=False)
    report=dict(source=audit,results=r,paths_per_start=N,sha256={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in (src,schedule)},
      limitations=["Drive interval is consecutive eligible actions in same fixed drive, offense and half; interval ends at next eligible action or half end, not official drive time of possession. Points include conversion/return events before next eligible action, not solely offense production. Prestart scoring kept separately; exact regulation ledger allocation checked.",
      "Matched sampled historical starts (up to one per game/team/half), 128 paths per model. Actual starting state is conditional input, not pregame information. Four-week frozen prior-only training, assumed release delay, historical corrected source.",
      "Whole-drive analog may have impossible elapsed time; report explicitly. Sequential engine jointly samples observed action, scoring and clock marks, clean transition arithmetic or observed displacement for exceptions, legal state bounds, timeout budget. Terminal events empirical, not explicit field goal/TD/penalty/return rules. No complete next-drive kickoff/field-position or player attribution. Timeout budget updates are constrained, but timeout counts do not yet condition donor selection.",
      "Reject incompatible donor transitions, up to 24 draws per step and 64 steps; flag unresolved paths, require >=95% completion for matched start in all six variants. Coverage and rejection rates mandatory, potential selection bias. No forced points/clock repair. No production or prospective accuracy claims.",
      "Team and opponent conditional donor pools shrink toward league using fixed support-based weights; no manual team-specific probabilities. Bucket choices and prior windows are experimental. Analog and snap results do not establish full-game predictive accuracy."])
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("DRIVE_TRANSITION_RESULTS",json.dumps(r),flush=True)
def recover_summary():
    """Recover persisted simulation outputs without resampling any paths."""
    out=Path("reports/drive_transition_research")
    files=[out/"drive_scores.parquet",out/"path_coverage.parquet",out/"observed_drive_intervals.parquet",out/"source_progress.json"]
    x=pd.read_parquet(files[0]);v=pd.read_parquet(files[1]);d=pd.read_parquet(files[2])
    audit=json.loads(files[3].read_text())
    key=["game_id","block","model"]
    if x.duplicated(key).any() or v.duplicated(key).any():raise ValueError("Duplicate simulation results")
    expected={"analog_league","analog_team","analog_matchup","snap_league","snap_team","snap_matchup"}
    if set(v.model)!=expected or set(x.model)!=expected:raise ValueError("Missing candidates")
    if not v.groupby(["game_id","block"]).model.nunique().eq(len(expected)).all():raise ValueError("Incomplete coverage ledger")
    if not v.groupby(["game_id","block"]).matched.nunique().eq(1).all():raise ValueError("Inconsistent matched flags")
    idx=pd.MultiIndex.from_frame(v.loc[v.matched.eq(1),key])
    if not idx.sort_values().equals(pd.MultiIndex.from_frame(x[key]).sort_values()):raise ValueError("Matched score coverage differs")
    if len(list(out.glob("fold_*.parquet")))!=49 or len(list(out.glob("coverage_*.parquet")))!=49:raise ValueError("Incomplete saved folds")
    if v[["game_id","block"]].drop_duplicates().shape[0]!=10364 or len(idx)!=8704*len(expected):raise ValueError("Unexpected archived coverage")
    r=summarize(x,v)
    pd.DataFrame(r).to_csv(out/"comparisons.csv",index=False)
    # Report how outcome-independent start sampling and model completion
    # affect the matched evaluation population, particularly late-game starts.
    starts=v.groupby(["game_id","block"],as_index=False).matched.first().merge(d,on=["game_id","block"],validate="one_to_one")
    starts["urgency"]=np.where(starts.half.eq(2)&starts.half_seconds_remaining.le(300),np.where(starts.score_differential.lt(0),"late_trailing",np.where(starts.score_differential.gt(0),"late_leading","late_tied")),"other")
    groups=[]
    for segment,g in starts.groupby("urgency"):
        for matched,h in g.groupby("matched"):
            groups.append(dict(urgency=segment,matched=int(matched),starts=len(h),clock=float(h.half_seconds_remaining.mean()),own_points=float(h.own.mean()),snaps=float(h.snaps.mean()),elapsed=float(h.gap.mean())))
    pd.DataFrame(groups).to_csv(out/"matched_selection_audit.csv",index=False)
    report=dict(source=audit,results=r,paths_per_start=N,recovered_from_run=49924220941,
      input_sha256={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files},selection=groups,
      limitations=["Recovery of original persisted draws, not a fresh run. Conditional observed starts; not pregame or full-game forecasts.",
                   "Matched score comparisons exclude starts where any candidate completed fewer than 95% paths. Selection audit reports the resulting bias; do not claim universal drive accuracy.",
                   "Analog infeasibility and sequential failed paths remain explicitly reported. Terminal rules and scoring marks are empirical; no production promotion."])
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("DRIVE_TRANSITION_RESULTS",json.dumps(r),flush=True)
    print("DRIVE_TRANSITION_SELECTION",json.dumps(groups),flush=True)

if __name__=="__main__":
    import sys
    if "--self-test" in sys.argv:unittest.main(argv=[sys.argv[0]])
    elif "--summarize-existing" in sys.argv:recover_summary()
    else:main()
