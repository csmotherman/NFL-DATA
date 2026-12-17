"""Pilot attribution on accepted clock-feasible snap paths.

Exact ordered transition/PBP bridge validated field-by-field before use.
Observed outcome marks travel with accepted transitions; actors drawn from
released player candidate shares. Regulation only, not a full rules engine.
"""
from pathlib import Path
import hashlib,json,time,unittest,zlib
import numpy as np
import pandas as pd
import nflreadpy as nfl
from nfl_edge import configure_cache
from chronology_audit import kickoff_utc
from team_play_policy_research import release_history
from free_game_research import bridge,make_pool,simulate,anchor_tilt
from conserved_player_counts import prepare,team_setup
from paired_yards_research import setup_rates,rate_for

N=256
FIELDS=["season","week","team","opponent_team","half","action","down","ydstogo","yardline_100","score_differential","half_seconds_remaining","posteam_timeouts_remaining","defteam_timeouts_remaining","yards"]
STATS=["attempts","completions","passing_yards","passing_tds","passing_interceptions","carries","rushing_yards","rushing_tds","targets","receptions","receiving_yards","receiving_tds"]
IDX={k:i for i,k in enumerate(STATS)}
PPR=np.array([0,0,.04,4,-2,0,.1,6,0,1,.1,6])
# PPR comparable core excludes interceptions, since the archived component
# core excludes them too; intercept credit separately reported.
CORE=PPR.copy();CORE[IDX["passing_interceptions"]]=0

def attach_receiver_marks(archive,fresh):
    # The archived action/outcome artifact retains complete_pass, sack,
    # scramble and interception flags, but not receiver identity. Only
    # retrieve the missing identity plus existing flags for revision checks.
    keys=["game_id","play_id"]
    flags=["complete_pass","sack","qb_scramble","interception"]
    need=keys+flags+["receiver_player_id"]
    if not set(need)<=set(fresh):raise ValueError("Missing receiver source fields "+str(sorted(set(need)-set(fresh))))
    if archive.duplicated(keys).any() or fresh.duplicated(keys).any():raise ValueError("Duplicate play key in receiver enrichment")
    z=archive.merge(fresh[need],on=keys,how="left",validate="one_to_one",indicator=True,suffixes=("","_fresh"),sort=False)
    if not z._merge.eq("both").all():raise ValueError("Unmatched archived play keys in receiver enrichment")
    for k in flags:
        same=z[k].eq(z[k+"_fresh"]).fillna(False)|(z[k].isna()&z[k+"_fresh"].isna())
        if not same.all():raise ValueError("Receiver source outcome revision "+k+" rows="+str(int((~same).sum())))
    return z.drop(columns=["_merge"]+[k+"_fresh" for k in flags])

def restore_receivers(raw,out):
    configure_cache(Path(".nfl_cache"))
    keys=["game_id","play_id"]
    fields=keys+["complete_pass","sack","qb_scramble","interception","receiver_player_id"]
    rows=[];audit=[]
    for year,g in raw.groupby("season",sort=True):
        fresh=nfl.load_pbp([int(year)]).select(fields).to_pandas()
        fresh=fresh.loc[fresh.game_id.isin(g.game_id)]
        z=attach_receiver_marks(g,fresh)
        rows.append(z)
        audit.append(dict(season=int(year),archived=len(g),matched=len(z),receiver_known=int(z.receiver_player_id.notna().sum())))
        print("PATH_ACTOR_RECEIVER_SOURCE",json.dumps(audit[-1]),flush=True)
    z=pd.concat(rows,ignore_index=True)
    z[keys+["receiver_player_id"]].to_parquet(out/"retrieved_receiver_marks.parquet",index=False)
    (out/"receiver_source_audit.json").write_text(json.dumps(audit,indent=2)+"\n")
    return z

def link(p,raw):
    a=p.copy();b=raw.sort_values(["game_id","play_id"]).copy()
    if b.duplicated(["game_id","play_id"]).any():raise ValueError("Duplicate raw key")
    a["ordinal"]=a.groupby("game_id",sort=False).cumcount()
    b["ordinal"]=b.groupby("game_id",sort=False).cumcount()
    cols=["game_id","ordinal","play_id","event","off_td","receiver_player_id"]+FIELDS
    if not set(cols)<=set(b):raise ValueError("Missing raw attribution marks: "+str(sorted(set(cols)-set(b))))
    x=a.merge(b[cols],on=["game_id","ordinal"],how="outer",suffixes=("","_raw"),validate="one_to_one",indicator=True,sort=False)
    if not x._merge.eq("both").all():raise ValueError("Transition/PBP row count mismatch")
    for k in FIELDS:
        same=x[k].eq(x[k+"_raw"]).fillna(False)|(x[k].isna()&x[k+"_raw"].isna())
        if not same.all():raise ValueError("Transition/PBP ordering mismatch "+k)
    return x.drop(columns=["_merge"]+[k+"_raw" for k in FIELDS])

def prob(a):
    p=a.redistribute.to_numpy(float)
    if not np.isclose(p.sum(),1) or (p<0).any():raise ValueError("Invalid role shares")
    return p

def weights(p,r):
    w=p*np.maximum(r,0)
    return w/w.sum() if w.sum()>0 else p

class Observer:
    def __init__(self,donors,teams,rates,seed,n=N):
        self.raw=donors
        self.rng=np.random.default_rng(seed);self.n=n
        self.m=teams;self.arr=[];self.players=[];self.maps=[]
        self.team_stats=np.zeros((n,2,len(STATS)),dtype=np.int32)
        self.diag=np.zeros((n,2,7),dtype=np.int32)
        # diagnostic marks: unknown scrimmage outcome, unassigned target,
        # offensive TD without supported actor, scoring contradiction,
        # terminal TD geometry mismatch, missing yard mark, fumble events.
        self.action=donors.action.to_numpy(int)
        self.y=donors.yards.to_numpy(float)
        self.base=donors.event.fillna(-2).to_numpy(int)//2
        self.fumble=donors.event.fillna(-2).to_numpy(int)%2==1
        self.td=donors.off_td.fillna(False).to_numpy(bool)
        self.target=(donors.receiver_player_id.notna()&donors.receiver_player_id.astype("string").str.strip().ne("").fillna(False)).to_numpy(bool)
        for m,r in zip(teams,rates):
            players=sorted(set().union(*(set(m[k].player_id) for k in ("attempts","carries","targets"))))
            self.players.append(players);self.arr.append(np.zeros((n,len(players),len(STATS)),dtype=np.int32))
            mapping={p:i for i,p in enumerate(players)}
            a={}
            for k in ("attempts","carries","targets"):
                p=prob(m[k]);idx=m[k].player_id.map(mapping).to_numpy(int)
                a[k]=(idx,p)
            for k,parent in (("passing_tds","attempts"),("rushing_tds","carries"),("receiving_tds","targets")):
                idx,p=a[parent]
                num=m[k]["mean"].to_numpy(float);den=m[parent]["mean"].to_numpy(float)
                a[k]=(idx,weights(p,np.divide(num,den,out=np.zeros_like(num),where=den>1e-12)))
            # Completion/target weights depend on previously estimated
            # conditional rates. Same actor gets opportunity + production.
            for k,parent,metric in (("completed_pass","attempts","completions"),("caught_target","targets","receptions")):
                idx,p=a[parent];a[k]=(idx,weights(p,np.clip(rate_for(r,m,metric,.65),0,1)))
            self.maps.append(a)
    def add(self,side,q,actor,field,v=1):
        np.add.at(self.arr[side],(q,actor,IDX[field]),v)
        np.add.at(self.team_stats,(q,np.full(len(q),side),np.full(len(q),IDX[field])),v)
    def choose(self,side,k,n):
        idx,p=self.maps[side][k]
        return self.rng.choice(idx,size=n,p=p)
    def accept(self,q,side,k,field,own,opp):
        for i in (0,1):
            mask=side==i
            if not mask.any():continue
            a=q[mask];j=k[mask];b=self.base[j];act=self.action[j];td=self.td[j];y=self.y[j];f=field[mask];points=own[mask]
            scr=act<2
            self.diag[a,i,0]+=scr&~np.isin(b,[0,1,2,3,4,5])
            self.diag[a,i,1]+=(np.isin(b,[2,5])&~self.target[j])
            self.diag[a,i,2]+=td&~np.isin(b,[0,1,4])
            self.diag[a,i,3]+=td&(points<6)
            self.diag[a,i,4]+=td&np.isin(b,[0,1,4])&np.isfinite(y)&(y!=f)
            self.diag[a,i,5]+=np.isin(b,[0,1,4])&~np.isfinite(y)
            self.diag[a,i,6]+=scr&self.fumble[j]
            for event in (0,1,2,4,5):
                for scoring in (False,True):
                    sel=(b==event)&(td==scoring)
                    if not sel.any():continue
                    path=a[sel];yard=np.nan_to_num(y[sel],nan=0.).astype(int)
                    if event in (0,4):
                        pid=self.choose(i,"rushing_tds" if scoring else "carries",len(path))
                        self.add(i,path,pid,"carries");self.add(i,path,pid,"rushing_yards",yard)
                        if scoring:self.add(i,path,pid,"rushing_tds")
                    elif event==1:
                        qb=self.choose(i,"passing_tds" if scoring else "completed_pass",len(path))
                        rec=self.choose(i,"receiving_tds" if scoring else "caught_target",len(path))
                        for f1,v in (("attempts",1),("completions",1),("passing_yards",yard)):self.add(i,path,qb,f1,v)
                        for f1,v in (("targets",1),("receptions",1),("receiving_yards",yard)):self.add(i,path,rec,f1,v)
                        if scoring:self.add(i,path,qb,"passing_tds");self.add(i,path,rec,"receiving_tds")
                    else:
                        qb=self.choose(i,"attempts",len(path));self.add(i,path,qb,"attempts")
                        if event==5:self.add(i,path,qb,"passing_interceptions")
                        hit=self.target[j[sel]]
                        if hit.any():
                            rec=self.choose(i,"targets",int(hit.sum()));self.add(i,path[hit],rec,"targets")
            # Kneels/spikes are separate archived actions. Credit their
            # observed mark to a passer-candidate, not a randomly chosen RB.
            for kind in (4,5):
                sel=act==kind
                if sel.any():
                    path=a[sel];qb=self.choose(i,"attempts",len(path))
                    if kind==4:
                        self.add(i,path,qb,"carries");self.add(i,path,qb,"rushing_yards",np.nan_to_num(y[sel],nan=0.).astype(int))
                    else:self.add(i,path,qb,"attempts")
    def finish(self,keep):
        self.keep=keep.copy();self.team_stats=self.team_stats[keep];self.diag=self.diag[keep]
        for i in (0,1):
            self.arr[i]=self.arr[i][keep]
            np.testing.assert_array_equal(self.arr[i].sum(1),self.team_stats[:,i])
        a=self.team_stats
        for u,v in (("completions","receptions"),("passing_yards","receiving_yards"),("passing_tds","receiving_tds")):
            np.testing.assert_array_equal(a[:,:,IDX[u]],a[:,:,IDX[v]])
        for u,v in (("completions","attempts"),("receptions","targets"),("passing_tds","completions"),("receiving_tds","receptions"),("rushing_tds","carries")):
            if any((b[:,:,IDX[u]]>b[:,:,IDX[v]]).any() for b in self.arr):raise ValueError("Actor capacity violation "+u)
        # A player can be absent from one market and present in another:
        # OUT is a player-game decision and must be consistent on all.
        for i,m in enumerate(self.m):
            bad=set().union(*(set(z.loc[z.out_flag,"player_id"]) for z in m.values()))
            for p in bad:
                if self.arr[i][:,self.players[i].index(p)].any():raise ValueError("OUT attribution")

def weighted_crps(x,w,y):
    order=np.argsort(x,axis=0);v=np.take_along_axis(x,order,axis=0);q=w[order]
    return (q*np.abs(v-y)).sum(0)-(q*v*(2*np.cumsum(q,axis=0)-q-1)).sum(0)

def evaluate(p,d,opens,truth,cols,s,a,rates,ppr,points):
    # 2 deterministic games/week; sample before any actual performance filter.
    g=points.loc[points.model.eq("rich_half3"),["game_id","ph","pa"]].merge(s[["game_id","season","week","home_team","away_team"]],on="game_id",validate="one_to_one")
    g=g.loc[g.season.ge(2020)&g.game_id.isin(a.game_id)&g.game_id.isin(truth.game_id)].copy()
    g["sample"]=[zlib.crc32((str(x)+"|actor-pilot-v1").encode()) for x in g.game_id]
    g=g.sort_values("sample").groupby(["season","week"],sort=False).head(2)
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
    pp=ppr.loc[ppr.model.eq("component_core_only"),["game_id","team","player_id","prior_pos","active_prior","actual_core","pred"]]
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
            observer=Observer(donor,m,rates2,zlib.crc32((r.game_id+"|actors").encode()))
            sc,h,t,di=simulate(r,o,pool,vals,clubs,"snap",1,n=N,observer=observer)
            valid=len(sc)>=.95*N
            diag=observer.diag.sum(axis=(0,1))
            # Report mismatches instead of hiding the empirical terminal
            # geometry approximation or dropping incompatible actual rows.
            td=observer.team_stats[:,:,IDX["passing_tds"]]+observer.team_stats[:,:,IDX["rushing_tds"]]
            over=(6*td>sc).sum()
            audits.append(dict(game_id=r.game_id,season=int(yr),week=int(r.week),paths=len(sc),matched=bool(valid),
                **{k:int(v) for k,v in zip(["unknown_scrimmage","unassigned_target","unsupported_off_td","td_score_contradiction","td_geometry_mismatch","missing_yard_mark","lost_fumble"],diag)},
                team_paths=int(2*len(sc)),td_points_exceed_score=int(over),score_own_td_credit=int(td.sum()),**{k:v for k,v in di.items() if k!="paths"}))
            if not valid:continue
            w,cal=anchor_tilt(sc,[r.ph,r.pa])
            y=scoretruth.loc[r.game_id,["home_points","away_points"]].to_numpy(float)
            for side in (0,1):
                team=(r.home_team,r.away_team)[side]
                row=dict(game_id=r.game_id,season=int(yr),week=int(r.week),team=team,score_actual=float(y[side]),score_pred=float(w@sc[:,side]),ess=float(cal["ess"]))
                for k,j in IDX.items():row[k]=float(w@observer.team_stats[:,side,j])
                teams.append(row)
                if not has_ot or pd.isna(ot.get(r.game_id,np.nan)) or float(ot[r.game_id])!=0:continue
                if (r.game_id,team) not in pg:continue
                v=pg[(r.game_id,team)].copy()
                lookup={p:j for j,p in enumerate(observer.players[side])}
                if not v.player_id.isin(lookup).all():raise ValueError("PPR candidate mismatch")
                ix=v.player_id.map(lookup).to_numpy(int)
                path=observer.arr[side][:,ix]@CORE
                actual=v.actual_core.to_numpy(float);pred=w@path
                for j,z in enumerate(v.itertuples(index=False)):
                    grades.append(dict(game_id=r.game_id,team=team,player_id=z.player_id,season=int(yr),week=int(r.week),position=z.prior_pos,
                       active=bool(z.active_prior),actual=float(actual[j]),pred=float(pred[j]),component=float(z.pred),
                       crps=float(weighted_crps(path[:,j:j+1],w,actual[j])[0])))
        print("PATH_ACTOR_FOLD",json.dumps(dict(season=int(yr),week=int(wk),games=len(q))),flush=True)
    return pd.DataFrame(audits),pd.DataFrame(grades),pd.DataFrame(teams),has_ot

class Tests(unittest.TestCase):
    def test_weighted_crps(self):
        self.assertAlmostEqual(weighted_crps(np.array([[0.],[2.]]),np.array([.5,.5]),1.)[0],.5)
    def test_weights(self):
        np.testing.assert_allclose(weights(np.array([.6,.4]),np.array([1.,0.])),[1,0])
    def test_receiver_source(self):
        a=pd.DataFrame(dict(game_id=["g","g"],play_id=[1,2],complete_pass=[1.,0.],sack=[0.,0.],qb_scramble=[0.,0.],interception=[0.,0.]))
        b=a.assign(receiver_player_id=["R",None]).iloc[::-1]
        z=attach_receiver_marks(a,b)
        self.assertEqual(z.receiver_player_id.iloc[0],"R")
        self.assertTrue(pd.isna(z.receiver_player_id.iloc[1]))
        with self.assertRaises(ValueError):attach_receiver_marks(a,b.iloc[:1])
        with self.assertRaises(ValueError):attach_receiver_marks(a,b.assign(complete_pass=0.))
    def test_bridge(self):
        base={k:[1.] for k in FIELDS};base.update(game_id=["g"],team=["A"],opponent_team=["B"])
        a=pd.DataFrame(base)
        b=a.assign(play_id=5,event=2,off_td=False,receiver_player_id="r",pass_attempt=1,complete_pass=1,qb_kneel=0,qb_spike=0)
        self.assertEqual(link(a,b).play_id.iloc[0],5)
        with self.assertRaises(ValueError):link(a,b.assign(yards=2.))

def main():
    root=Path("reports");out=root/"path_actor_pilot";out.mkdir(parents=True,exist_ok=True)
    drive=root/"drive_transition_research"
    paths=[drive/"joint_snap_transitions.parquet",drive/"observed_drive_intervals.parquet",drive/"prestart_scoring.csv",
      root/"play_outcome_research/observed_outcome_transitions.parquet",root/"feature_family_ablation/retrieved_schedule.parquet",
      root/"availability_audit/availability_predictions.parquet",root/"touchdown_research/touchdown_predictions.parquet",
      root/"positional_efficiency/player_efficiency_predictions.parquet",root/"ppr_research/ppr_predictions.parquet",root/"recency_research/point_forecasts.parquet"]
    p,d=pd.read_parquet(paths[0]),pd.read_parquet(paths[1]);pre=pd.read_csv(paths[2])
    raw,s,u,t,e,pp,points=[pd.read_parquet(f) for f in paths[3:]]
    s["kickoff"]=kickoff_utc(s)
    raw=restore_receivers(raw,out)
    p=link(p,raw);p,d,o,truth,cols,source=bridge(p,d,s,pre)
    print("PATH_ACTOR_SOURCE",json.dumps(source),flush=True)
    a,_=prepare(u,t,s);rates=setup_rates(e);tick=time.perf_counter()
    c,x,v,has_ot=evaluate(p,d,o,truth,cols,s,a,rates,pp,points)
    c.to_csv(out/"path_audit.csv",index=False);x.to_parquet(out/"player_scores.parquet",index=False);v.to_parquet(out/"team_stats.parquet",index=False)
    result=[]
    if not x.empty:
        for label,g in (("all",x),("prior5",x.loc[x.active])):
            for role,z in [("ALL",g)]+list(g.groupby("position")):
                if z.empty:continue
                result.append(dict(segment=label,position=role,n=len(z),mae=float((z.pred-z.actual).abs().mean()),
                    baseline_mae=float((z.component-z.actual).abs().mean()),bias=float((z.pred-z.actual).mean()),crps=float(z.crps.mean())))
    summary={k:int(c[k].sum()) for k in ("paths","team_paths","unknown_scrimmage","unassigned_target","unsupported_off_td","td_score_contradiction","td_geometry_mismatch","missing_yard_mark","lost_fumble","td_points_exceed_score","score_own_td_credit")}
    summary.update(games=len(c),matched=int(c.matched.sum()),ot_flag_available=bool(has_ot),seconds=time.perf_counter()-tick)
    report=dict(source=source,audit=summary,results=result,sha256={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in paths},
      limitations=["Pilot 2 games/week, 256 attempted regulation paths/game, prior-only four-week frozen clock engine. Same accepted transition IDs and engine RNG, separate actor RNG; not a validated 10000-path production system.",
        "Receiver identities re-retrieved by exact play key, archived outcome flags checked; fresh source vintage not proven identical for receiver identity. Role shares and TD/completion rates from prior forecasts, fixed within game; no situation-specific player availability or role change model. No actual target participants used. Known OUT excluded via pinned shares only 2019–24. Unknown bucket retained.",
        "Ordinary accepted pass completion credits identical yards to passer and receiver; donor yards_gained may differ from official individual credit on laterals/penalties; missing yard marks counted and treated as zero modeled mark. Kneel/spike approximate QB via attempt share. Lost fumbles not allocated; unassigned targets, unsupported event and TD score/geometry contradictions audited, not repaired.",
        "Regulation score anchor tilt, no overtime player paths. Core fantasy comparison only explicit non-OT games, uses Phase27 archived core truth and point baseline. No interceptions in compared core; no full PPR or full score ledger claim. No independent holdout or production changes."])
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("PATH_ACTOR_AUDIT",json.dumps(summary),flush=True);print("PATH_ACTOR_RESULTS",json.dumps(result),flush=True)
if __name__=="__main__":
    import sys
    if "--self-test" in sys.argv:unittest.main(argv=[sys.argv[0]])
    else:main()
