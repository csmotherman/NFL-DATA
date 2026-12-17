"""First free-running regulation game prototype from observed drive/snap marks.

No actual target-game drive starts or play outcomes are supplied to simulation.
Observed next eligible possession states are coupled to terminal donors.
Empirical terminal marks, not a rules-complete penalty/kickoff/OT engine.
"""
from pathlib import Path
import json,time,hashlib,zlib,unittest
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from chronology_audit import kickoff_utc
from team_play_policy_research import release_history
from drive_transition_research import DONOR,OUT
from clock_feasible_drive import ClockPools
from advanced_game_tournament import distribution,matched_summary
from final_score_research import compress,extend,ot_kernel,grade_one,FINAL,validate
from long_game_benchmark import KEY,Y

N=256
MODEL="rich_half3"
BRIDGE=["next_d","next_t","next_f","bridge_own_to","bridge_opp_to"]
SCRIPT=["score","half","blocks","snaps","dropbacks","rushes","huddles"]
def bridge(p,d,s,pre):
    p=p.copy().reset_index(drop=True)
    k=["game_id","block"];g=p.groupby("game_id",sort=False)
    cols=["half","team","block","down","ydstogo","yardline_100","half_seconds_remaining","posteam_timeouts_remaining","defteam_timeouts_remaining"]
    nxt=g[cols].shift(-1)
    same=p.half.eq(nxt.half);term=~p.block.eq(nxt.block);sw=same&~p.team.eq(nxt.team)
    if not (term==p.terminal.astype(bool)).all() or not ((~same)==p.half_end.astype(bool)).all() or not (sw==p.switch.astype(bool)).all():
        raise ValueError("Original transition ordering failed bridge reconciliation")
    gap=(p.half_seconds_remaining-nxt.half_seconds_remaining).where(same,p.half_seconds_remaining)
    np.testing.assert_allclose(gap,p.gap,equal_nan=True)
    for name,col in (("next_d","down"),("next_t","ydstogo"),("next_f","yardline_100")):
        p[name]=nxt[col].where(same)
    p["next_own_abs"]=np.where(sw,nxt.defteam_timeouts_remaining,nxt.posteam_timeouts_remaining)
    p["next_opp_abs"]=np.where(sw,nxt.posteam_timeouts_remaining,nxt.defteam_timeouts_remaining)
    p["bridge_own_to"]=(p.next_own_abs-p.posteam_timeouts_remaining).where(same)
    p["bridge_opp_to"]=(p.next_opp_abs-p.defteam_timeouts_remaining).where(same)
    last=p.groupby(k,sort=False).tail(1)[k+BRIDGE[:3]+["next_own_abs","next_opp_abs"]]
    d=d.merge(last,on=k,validate="one_to_one")
    d["bridge_own_to"]=d.next_own_abs-d.posteam_timeouts_remaining
    d["bridge_opp_to"]=d.next_opp_abs-d.defteam_timeouts_remaining
    # Strict bridge eligibility, retain all source rows for actual game truth.
    for z,bad in ((p,"block_bad"),(d,"bad")):
        end=z.half_end.astype(bool)
        terminal=z.terminal.astype(bool) if bad=="block_bad" else np.ones(len(z),bool)
        check=terminal&~end
        z["bridge_bad"]=z[bad].astype(bool) | (check&(~z.next_d.isin([1,2,3,4])|~z.next_f.between(1,99)|~z.next_t.between(1,99)|z.next_t.gt(z.next_f)|~z.bridge_own_to.between(-3,0)|~z.bridge_opp_to.between(-3,0)))
    # Paired opener states per historical game; no target opener is used.
    sides=s[["game_id","home_team","away_team"]]
    a=p.groupby(["game_id","half"],sort=False).head(1).merge(sides,on="game_id",validate="many_to_one")
    if not (a.team.eq(a.home_team)|a.team.eq(a.away_team)).all():raise ValueError("Opener team alignment")
    a=a.merge(pre,on=["game_id","half"],validate="one_to_one")
    a["home_offense"]=a.team.eq(a.home_team).astype(int)
    open_cols=["home_offense","down","ydstogo","yardline_100","half_seconds_remaining","posteam_timeouts_remaining","defteam_timeouts_remaining","home","away"]
    a["ok"]=a.down.isin([1,2,3,4])&a.ydstogo.between(1,99)&a.ydstogo.le(a.yardline_100)&a.yardline_100.between(1,99)&a.half_seconds_remaining.between(1,1800)&a.posteam_timeouts_remaining.between(0,3)&a.defteam_timeouts_remaining.between(0,3)
    a=a.loc[a.ok]
    opens=a.pivot(index="game_id",columns="half",values=open_cols).dropna()
    opens=opens.reindex(columns=pd.MultiIndex.from_product([open_cols,[1,2]]))
    opens.columns=[f"{k}_{h}" for k,h in opens.columns]
    opens=opens.reset_index()
    # Score and script truth: ALL original intervals, including excluded donors.
    t=d.merge(sides,on="game_id",validate="many_to_one")
    home=t.team.eq(t.home_team)
    t["home"]=np.where(home,t.own,t.opp);t["away"]=np.where(home,t.opp,t.own)
    truth=t.groupby("game_id")[["home","away"]].sum().add(pre.groupby("game_id")[["home","away"]].sum(),fill_value=0)
    truth=truth.rename(columns={"home":"home_points","away":"away_points"}).reset_index()
    first=t.loc[t.half.eq(1)].groupby("game_id")[["home","away"]].sum().add(pre.loc[pre.half.eq(1)].groupby("game_id")[["home","away"]].sum(),fill_value=0)
    for side in ("home","away"):truth=truth.merge(first[[side]].rename(columns={side:side+"_half"}).reset_index(),on="game_id",validate="one_to_one")
    t["blocks"]=1
    for side in ("home","away"):
        q=t.loc[t.team.eq(t[side+"_team"])].groupby("game_id")[["blocks","snaps","dropbacks","rushes","huddles"]].sum().add_prefix(side+"_")
        truth=truth.merge(q.reset_index(),on="game_id",validate="one_to_one")
    audit=dict(games=len(truth),actions=len(p),blocks=len(d),snap_bridge_bad=int(p.bridge_bad.sum()),drive_bridge_bad=int(d.bridge_bad.sum()),paired_openers=len(opens))
    return p,d,opens,truth,open_cols,audit

def make_pool(p,clubs,kind):
    # Every non-half-ending transition must leave time for its next action.
    # ClockPools adds one second to required duration on nonterminal snaps.
    # For analogs, a copied gap adds one second solely for index feasibility.
    q=p.loc[~p.bridge_bad].copy()
    if kind=="snap":q["terminal"]=q.half_end
    else:q["gap"]=q.gap+(~q.half_end.astype(bool)).astype(int)
    pool=ClockPools(q,clubs,kind)
    a=p.loc[q.index]
    if kind=="snap":return pool,a[DONOR+BRIDGE].fillna(0).to_numpy(float)
    return pool,a[OUT+["half_end","switch"]+BRIDGE].fillna(0).to_numpy(float)

def simulate(r,opener,pool,a,clubs,kind,adjust,n=N,observer=None):
    rng=np.random.default_rng(zlib.crc32((r.game_id+"|game|"+kind).encode()))
    ix=rng.integers(len(opener),size=n);start=opener[ix]
    score=np.zeros((n,2),int);halftime=np.zeros_like(score)
    stats=np.zeros((n,2,5),int)
    bad=np.zeros(n,bool);draws=rejects=0
    for half in (1,2):
        v=start[:,:,half-1]
        # side 0=home, 1=away. Initial scoring and elapsed kickoff interval
        # are paired observed historical values, not simulated target data.
        side=1-v[:,0].astype(int);d,t,f,c,ot,dt=[v[:,j].astype(int).copy() for j in range(1,7)]
        score+=v[:,7:9].astype(int)
        alive=~bad
        stats[np.arange(n)[alive],side[alive],0]+=1
        for step in range(400):
            j=np.flatnonzero(alive)
            if not len(j):break
            for attempt in range(48):
                if not len(j):break
                off=np.where(side[j]==0,clubs[r.home_team],clubs[r.away_team])
                de=np.where(side[j]==0,clubs[r.away_team],clubs[r.home_team])
                m=score[j,side[j]]-score[j,1-side[j]]
                k,l=pool.draw(d[j],t[j],f[j],m,c[j],np.full(len(j),half),ot[j],dt[j],off,de,rng,adjust)
                vals=a[k]
                if kind=="snap":
                    action,y,own,opp,gap,term,he,sw,fd,nd,line,clean,od,dd,huddle,bd,bt,bf,bod,bdd=vals.T
                    term=term.astype(bool);clean=clean.astype(bool)
                    nf=np.where(clean,f[j]-y,f[j]+fd)
                    first=np.where(clean,y>=t[j],nd==1)
                    newd=np.where(clean,np.where(first,1,d[j]+1),nd)
                    newt=np.where(first,np.minimum(10,nf),np.where(clean,t[j]-y,t[j]+fd+line))
                    newd=np.where(term,bd,newd);newt=np.where(term,bt,newt);nf=np.where(term,bf,nf)
                    no=ot[j]+np.where(term,bod,od);nt=dt[j]+np.where(term,bdd,dd)
                    counts=np.column_stack([action<2,action==0,action==1,huddle])
                else:
                    own,opp,gap,sn,dr,ru,hu,he,sw,bd,bt,bf,bod,bdd=vals.T
                    term=np.ones(len(j),bool);newd=bd;newt=bt;nf=bf
                    no=ot[j]+bod;nt=dt[j]+bdd
                    counts=np.column_stack([sn,dr,ru,hu])
                he=he.astype(bool);sw=sw.astype(bool)
                valid=(l>=0)&(gap<=c[j])&(he|(gap<c[j]))
                valid &= he|((newd>=1)&(newd<=4)&(nf>=1)&(nf<=99)&(newt>=1)&(newt<=nf)&(no>=0)&(no<=3)&(nt>=0)&(nt<=3))
                # Optional research geometry gate; no change to default
                # engine behavior, RNG or observer on existing runs.
                if observer is not None and hasattr(observer,"feasible"):
                    valid &= observer.feasible(j,side[j],k,f[j],own,opp,valid.copy())
                draws+=len(j);rejects+=int((~valid).sum())
                if valid.any():
                    q=j[valid];old=side[q].copy()
                    if observer is not None:
                        observer.accept(q,old,k[valid],f[q].copy(),own[valid],opp[valid])
                    score[q,old]+=own[valid].astype(int);score[q,1-old]+=opp[valid].astype(int)
                    stats[q,old,1:]+=counts[valid].astype(int)
                    c[q]-=np.where(he[valid],c[q],gap[valid]).astype(int)
                    end=he[valid]
                    alive[q[end]]=False
                    keep=~end;z=q[keep];flip=sw[valid][keep]
                    side[z]=np.where(flip,1-side[z],side[z])
                    d[z]=newd[valid][keep].astype(int);t[z]=newt[valid][keep].astype(int);f[z]=nf[valid][keep].astype(int)
                    ot[z]=np.where(flip,nt[valid][keep],no[valid][keep]).astype(int)
                    dt[z]=np.where(flip,no[valid][keep],nt[valid][keep]).astype(int)
                    new=term[valid][keep];stats[z[new],side[z[new]],0]+=1
                j=j[~valid]
            if len(j):bad[j]=True;alive[j]=False
        bad|=alive
        if (c[~bad]!=0).any():raise ValueError("Completed half with residual clock")
        if half==1:halftime=score.copy()
    if (score<0).any() or (halftime>score).any():raise ValueError("Invalid scores")
    np.testing.assert_array_equal(stats[:,:,1],stats[:,:,2]+stats[:,:,3])
    keep=~bad
    if observer is not None:observer.finish(keep)
    return score[keep],halftime[keep],stats[keep],dict(paths=int(keep.sum()),invalid=float(bad.mean()),rejection=rejects/max(draws,1))

def anchor_tilt(a,target):
    # Same complete game paths, score mean tilt toward independent pregame
    # anchor. No actual score or score-only path mixed into script outputs.
    z=(a-a.mean(axis=0))/10.;t=(np.asarray(target)-a.mean(axis=0))/10.
    n=len(a)
    def weights(b):
        v=z@b;v-=v.max();q=np.exp(v);return q/q.sum()
    def obj(b):
        v=z@b;mx=v.max();q=np.exp(v-mx);tot=q.sum();q/=tot
        return float(mx+np.log(tot/n)-t@b+.0025*(b@b)),z.T@q-t+.005*b
    opt=minimize(obj,np.zeros(2),jac=True,method="L-BFGS-B",bounds=[(-10,10)]*2)
    b=opt.x;w=weights(b);damped=0
    if 1/(n*np.square(w).sum())<.5:
        lo=0.;hi=1.
        for _ in range(25):
            mid=(lo+hi)/2
            if 1/(n*np.square(weights(b*mid)).sum())>=.5:lo=mid
            else:hi=mid
        w=weights(b*lo);damped=1
    return w,dict(ess=float(1/(n*np.square(w).sum())),damped=damped,success=int(opt.success),anchor_error=float(np.linalg.norm(w@a-target)))

def grade(r,a,w,inc,pr,label):
    v,q=compress(a,w)
    base=dict(game_id=r.game_id,season=int(r.season),week=int(r.week),model=label)
    reg=dict(**base,**grade_one(v,q,r.home_points,r.away_points))
    v,q=extend(v,q,inc,pr)
    final=dict(**base,**grade_one(v,q,r.home_score,r.away_score))
    return reg,final

def scripts(r,a,h,t,w,label,diag):
    row=dict(game_id=r.game_id,season=int(r.season),week=int(r.week),model=label,**diag)
    for k,v in zip(SCRIPT,[a,h]+[t[:,:,i] for i in range(5)]):
        for i,side in enumerate(("home","away")):
            actual=getattr(r,side+"_points" if k=="score" else side+"_"+k)
            row[side+"_"+k+"_actual"]=int(actual)
            row[side+"_"+k+"_pred"]=float(w@v[:,i])
    row["anchor_home"]=float(r.ph);row["anchor_away"]=float(r.pa)
    return row

def evaluate(p,d,o,truth,panel,points,s,open_cols,out):
    g=points.loc[points.model.eq(MODEL)].merge(panel[["game_id"]+FINAL],on="game_id",validate="one_to_one")
    z=g.merge(truth.drop(columns=Y),on="game_id",validate="one_to_one")
    v=truth.merge(panel[["game_id"]+Y],on="game_id",suffixes=("_marks","_panel"),validate="one_to_one")
    for k in Y:
        if not v[k+"_marks"].eq(v[k+"_panel"]).all():raise ValueError("Drive score truth differs from regulation panel")
    hist=panel[KEY+Y+FINAL].merge(g[["game_id","ph","pa"]],on="game_id",how="left",validate="one_to_one")
    clubs={k:i for i,k in enumerate(sorted(set(p.team)|set(p.opponent_team)))}
    z=z.loc[z.season.ge(2017)].copy();z["refit_week"]=((z.week-1)//4)*4+1
    regs=[];finals=[];rows=[];coverage=[]
    for (yr,wk),q in z.groupby(["season","refit_week"],sort=True):
        tick=time.perf_counter();ids=set(release_history(s,yr,wk))
        if ids&set(q.game_id):raise ValueError("Future exposure")
        train=p.loc[p.game_id.isin(ids)];dr=d.loc[d.game_id.isin(ids)]
        opens=o.loc[o.game_id.isin(ids),[f"{k}_{h}" for k in open_cols for h in (1,2)]].to_numpy(float).reshape(-1,len(open_cols),2)
        if not len(opens):raise ValueError("Missing opener history")
        snap,sa=make_pool(train,clubs,"snap");analog,da=make_pool(dr,clubs,"drive")
        earlier=g.loc[g.season.between(yr-3,yr-1)]
        if len(earlier)<250:raise ValueError("Insufficient empirical anchor history")
        fold_r=[];fold_f=[];fold_s=[];fold_c=[]
        for r in q.itertuples(index=False):
            empirical,ew=distribution(r,earlier,True)
            inc,pr=ot_kernel(hist,yr,r.ph-r.pa,"era_local")
            candidates=[]
            for label,kind,pool,a,adj in (("analog_team","drive",analog,da,1),("snap_league","snap",snap,sa,0),("snap_team","snap",snap,sa,1)):
                sc,h,t,diag=simulate(r,opens,pool,a,clubs,kind,adj)
                fold_c.append(dict(game_id=r.game_id,season=int(yr),week=int(r.week),model=label,**diag))
                candidates.append((label,sc,h,t,diag))
            matched=all(len(c[1])>=.95*N for c in candidates)
            for c in fold_c[-len(candidates):]:c["matched"]=int(matched)
            if not matched:continue
            rr,ff=grade(r,empirical,ew,inc,pr,"empirical");fold_r.append(rr);fold_f.append(ff)
            for label,sc,h,t,diag in candidates:
                uniform=np.full(len(sc),1/len(sc));w,cal=anchor_tilt(sc,[r.ph,r.pa])
                for suffix,weight,info in (("",uniform,dict(ess=1.,damped=0,success=1,anchor_error=float(np.linalg.norm(sc.mean(axis=0)-[r.ph,r.pa])))),("_anchor",w,cal)):
                    rr,ff=grade(r,sc,weight,inc,pr,label+suffix);fold_r.append(rr);fold_f.append(ff)
                    fold_s.append(scripts(r,sc,h,t,weight,label+suffix,{**diag,**info}))
        for name,buf,coll in (("reg",fold_r,regs),("final",fold_f,finals),("script",fold_s,rows),("coverage",fold_c,coverage)):
            frame=pd.DataFrame(buf);coll.append(frame);frame.to_parquet(out/f"{name}_{yr}_{wk:02d}.parquet",index=False)
        print("FREE_GAME_FOLD",json.dumps(dict(season=int(yr),week=int(wk),games=len(q),matched=len(fold_r)//7,seconds=time.perf_counter()-tick)),flush=True)
    return tuple(pd.concat(x,ignore_index=True) for x in (regs,finals,rows,coverage))

class Tests(unittest.TestCase):
    def test_tilt(self):
        a=np.array([[7,7],[14,7],[21,14]])
        w,d=anchor_tilt(a,[18,12]);self.assertAlmostEqual(w.sum(),1);self.assertGreater(w@a[:,0],a[:,0].mean());self.assertGreaterEqual(d["ess"],.5-1e-7)
    def test_complete_half(self):
        from types import SimpleNamespace
        class Pool:
            def draw(self,*args):
                n=len(args[0]);return np.zeros(n,int),np.ones(n,int)
        r=SimpleNamespace(game_id="g",home_team="A",away_team="B")
        # Each half: one observed TD bundle, all remaining clock charged.
        opening=np.array([[[1,0],[1,1],[10,10],[80,80],[1800,1800],[3,3],[3,3],[0,0],[0,0]]],float)
        a=np.array([[1,80,7,0,1800,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0]],float)
        sc,h,t,di=simulate(r,opening,Pool(),a,{"A":0,"B":1},"snap",0,n=4)
        np.testing.assert_array_equal(sc,np.tile([7,7],(4,1)));np.testing.assert_array_equal(h,np.tile([7,0],(4,1)));self.assertEqual(di["invalid"],0)

def main():
    root=Path("reports");out=root/"free_game_research";out.mkdir(parents=True,exist_ok=True)
    src=root/"drive_transition_research"
    files=[src/"joint_snap_transitions.parquet",src/"observed_drive_intervals.parquet",src/"prestart_scoring.csv",root/"feature_family_ablation/retrieved_schedule.parquet",root/"long_game_benchmark/panel.parquet",root/"recency_research/point_forecasts.parquet"]
    p,d=pd.read_parquet(files[0]),pd.read_parquet(files[1]);pre=pd.read_csv(files[2]);s,panel,points=[pd.read_parquet(f) for f in files[3:]]
    s["kickoff"]=kickoff_utc(s);validate(panel)
    p,d,o,truth,cols,audit=bridge(p,d,s,pre)
    print("FREE_GAME_SOURCE",json.dumps(audit),flush=True)
    p[["game_id","block","terminal","half_end","switch","bridge_bad"]+BRIDGE].to_parquet(out/"snap_bridge.parquet",index=False)
    d.to_parquet(out/"drive_bridge.parquet",index=False);o.to_parquet(out/"paired_openers.parquet",index=False)
    reg,final,script,cov=evaluate(p,d,o,truth,panel,points,s,cols,out)
    for name,v in (("regulation_scores",reg),("final_scores",final),("scripts",script),("coverage",cov)):
        v.to_parquet(out/(name+".parquet"),index=False)
    rr=matched_summary(reg,"empirical");ff=matched_summary(final,"empirical")
    ss=[];cc=[]
    for window,x in (("2017_24",script.loc[script.season.between(2017,2024)]),("2025",script.loc[script.season.eq(2025)]),("2026",script.loc[script.season.eq(2026)])):
        for name,g in x.groupby("model"):
            row=dict(window=window,model=name,n=len(g),ess=float(g.ess.mean()),min_ess=float(g.ess.min()),anchor_error=float(g.anchor_error.mean()))
            for side in ("home","away"):
                for k in SCRIPT:
                    col=side+"_"+k;row[col+"_pred"]=float(g[col+"_pred"].mean());row[col+"_actual"]=float(g[col+"_actual"].mean());row[col+"_mae"]=float((g[col+"_pred"]-g[col+"_actual"]).abs().mean())
            ss.append(row)
    for (yr,name),g in cov.groupby(["season","model"]):
        cc.append(dict(season=int(yr),model=name,games=len(g),matched=int(g.matched.sum()),invalid=float(g.invalid.mean()),rejection=float(g.rejection.mean())))
    report=dict(source=audit,regulation=rr,final=ff,scripts=ss,coverage=cc,paths=N,sha256={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
        limitations=["Free-running regulation prototype, 256 paths/game, four-week frozen prior-only pools. No target observed opening or drive state supplied. Prior paired opening state includes empirical kickoff time/score marks.",
          "Joint historical terminal donors supply next possession side/field/down/distance and timeout consumption; absolute field position is transplanted from contextual donors, not a rules-complete turnover/kickoff/penalty engine. Some zero-clock source events may be excluded; no forced termination or invented scores.",
          "Three raw engines (whole-drive team, snap league, snap team), each with independent pregame two-score moment weighting. Does not implement Phase16 conditional per-drive calibration; compares full-path pregame anchor as separate hypothesis. ESS floor 50%.",
          "Game comparisons matched only when all engines complete >=95% paths; coverage reported. Common historical OT kernel on tied regulation scores, not simulated overtime scripts. No player attribution. 256-path screening before 10000-path convergence and prospective evaluation; no production change."])
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    for k,v in (("REG",rr),("FINAL",ff),("SCRIPTS",ss),("COVERAGE",cc)):print("FREE_GAME_"+k,json.dumps(v),flush=True)
if __name__=="__main__":
    import sys
    if "--self-test" in sys.argv:unittest.main(argv=[sys.argv[0]])
    else:main()
