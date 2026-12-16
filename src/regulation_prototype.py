"""First end-to-end regulation score prototype; isolated research, NOT NFL rules engine.

Uses only prior games and scheduled teams. Paired historical opening events
preserve both halves' first observed candidate possession and scoring. Candidate
interval sampling preserves joint outcomes and exact integer clock bounds.
No overtime, player allocations, live availability, or official drive counts.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from matchup_joint_research import prepare,VECTOR
from nfl_edge import configure_cache,normalize_schedule
from schedule_loader import load_nflverse_schedules

CLOCK=[0,30,60,120,180,300,600,900,1200,1500]
FIELD=[0,20,40,60,80]
LEAD=[-1000,-14,-7,0,1,8,15]
OPEN=["elapsed","next_field","next_home","home_points","away_points"]

def opening_pairs(z,s):
    p=z.loc[z.kind.eq("opening")].merge(s[["game_id","home_team","away_team","gameday"]],on="game_id",validate="many_to_one")
    p["gameday"]=pd.to_datetime(p.gameday)
    valid=p.clock_order_valid&~p.no_candidate_half&p.next_field.between(1,100)&p.elapsed.between(0,1800)&(p.next_team.eq(p.home_team)|p.next_team.eq(p.away_team))
    p=p.loc[valid].copy();p["next_home"]=p.next_team.eq(p.home_team).astype(int)
    if p.duplicated(["game_id","half"]).any():raise ValueError("Duplicate opening")
    keys=["game_id","season","week","gameday"]
    a=p.pivot(index=keys,columns="half",values=OPEN).dropna()
    a.columns=[f"{k}_{h}" for k,h in a.columns]
    return a.reset_index()

def binned(clock,field,lead):
    return (np.searchsorted(CLOCK,clock,side="right")-1,np.searchsorted(FIELD,field,side="left")-1,np.searchsorted(LEAD,lead,side="right")-1)

class Pool:
    """Pre-indexed terminal and continuation donors. Clock truncation exact."""
    def __init__(self,x,ids):
        ids=np.asarray(ids,dtype=int)
        self.term=ids[x[ids,3]==1]
        q=ids[(x[ids,3]==0)&(x[ids,2]>0)]
        self.cont=q[np.argsort(x[q,2])]
        self.duration=x[self.cont,2]
    def count(self,clock):
        return len(self.term)+int(np.searchsorted(self.duration,clock,side="right"))
    def pick(self,clock,rng):
        k=int(np.searchsorted(self.duration,clock,side="right"))
        n=len(self.term)+k
        if not n:return None
        i=int(rng.integers(n))
        return int(self.term[i]) if i<len(self.term) else int(self.cont[i-len(self.term)])

class Sampler:
    def __init__(self,train):
        self.v=train[VECTOR].to_numpy(float)
        z=train.copy().reset_index(drop=True)
        z["cb"],z["fb"],z["lb"]=binned(z.start_clock,z.start_field,z.start_lead)
        self.pools={}
        for keys in (["cb"],["cb","fb"],["cb","fb","lb"],["cb","fb","lb","half"],["cb","start_team"],["cb","opponent_team"],["cb","fb","start_team"],["cb","fb","opponent_team"]):
            k=tuple(keys)
            self.pools[k]={tuple(idx) if isinstance(idx,tuple) else (idx,):Pool(self.v,ids) for idx,ids in z.groupby(keys,observed=True).indices.items()}
        self.all=Pool(self.v,np.arange(len(z)))
    def get(self,keys,values):
        return self.pools[tuple(keys)].get(tuple(values))
    def draw(self,clock,field,lead,half,off,de,units,rng):
        cb,fb,lb=binned(clock,field,lead)
        cb,fb,lb=int(cb),int(fb),int(lb)
        # Finest context is mixed with progressively broader same-clock
        # contexts. Use global only if no matching clock donor is feasible.
        base=self.get(["cb"],[cb]);fallback=False
        if base is None or not base.count(clock):
            base=self.all;fallback=True
        pool=base
        for keys,vals,strength in ((["cb","fb"],[cb,fb],100),(["cb","fb","lb"],[cb,fb,lb],80),(["cb","fb","lb","half"],[cb,fb,lb,half],80)):
            q=self.get(keys,vals);n=q.count(clock) if q is not None else 0
            if n and rng.random()<n/(n+strength):pool=q
        if units:
            # The team-specific mixture is exploratory; previous one-step
            # research showed no conclusive incremental benefit.
            for side,team in (("start_team",off),("opponent_team",de)):
                q=self.get(["cb","fb",side],[cb,fb,team])
                n=q.count(clock) if q is not None else 0
                if not n:q=self.get(["cb",side],[cb,team]);n=q.count(clock) if q is not None else 0
                if n and rng.random()<.25*n/(n+40):pool=q
        idx=pool.pick(clock,rng)
        if idx is None:raise ValueError("No feasible historical interval")
        d=self.v[idx].copy()
        if d[3]==1:d[2]=clock
        if not (0<=d[2]<=clock) or (d[3]==0 and d[2]<=0):raise ValueError("Clock invariant")
        if d[3]==0 and not 1<=d[4]<=100:raise ValueError("Field invariant")
        if not np.all(d[:3]>=0):raise ValueError("Negative points or elapsed")
        return d,fallback

def simulate(sampler,opening,home,away,units,rng):
    scores=np.zeros(2);snaps=np.zeros(2);starts=np.zeros(2);fallback=0;zero_clock=0
    for half in (1,2):
        a=opening[half-1]
        clock=int(1800-a[0]);field=float(a[1]);side=0 if a[2] else 1
        scores+=a[3:5]
        # Permit zero-clock candidate only as a terminal interval. Positive
        # continuation elapsed ensures termination even with untimed downs.
        n=0
        while True:
            n+=1
            if n>1802:raise ValueError("Nonterminating half")
            lead=scores[side]-scores[1-side]
            off,de=(home,away) if side==0 else (away,home)
            d,f=sampler.draw(clock,field,lead,half,off,de,units,rng)
            fallback+=f;zero_clock+=int(clock==0)
            scores[side]+=d[0];scores[1-side]+=d[1];snaps[side]+=d[6];starts[side]+=1
            clock-=int(d[2])
            if clock<0:raise ValueError("Negative clock")
            if d[3]==1:
                if clock!=0:raise ValueError("Terminal did not exhaust half")
                break
            field=d[4];side=side if d[5] else 1-side
    if not np.all(np.isfinite(scores)) or not np.all(scores==np.floor(scores)):raise ValueError("Invalid points")
    return np.r_[scores,snaps,starts,fallback,zero_clock]

def prior(x,year,week,cut):
    return x.loc[x.gameday.lt(cut)&x.season.ge(year-3)&((x.season<year)|(x.season.eq(year)&x.week.lt(week)))]

def baseline_scores(h,home,away,n,rng):
    # Baseline uses league-oriented historical regulation score pairs and
    # shifts their means to recent offense/defense averages, preserving covariance.
    a=h[["home_points","away_points"]].to_numpy(float)
    avg=a.mean(axis=0)
    def team(t):
        z=h.loc[h.home_team.eq(t)|h.away_team.eq(t)].sort_values(["gameday","game_id"]).tail(8)
        if z.empty:return float(avg.mean()),float(avg.mean())
        return (float(z.home_points.where(z.home_team.eq(t),z.away_points).mean()),float(z.away_points.where(z.home_team.eq(t),z.home_points).mean()))
    hf,ha=team(home);af,aa=team(away)
    # Fixed shrinkage toward league orientation; no market inputs.
    target=.75*np.array([(hf+aa)/2,(af+ha)/2])+.25*avg
    return np.maximum(0,np.rint(a[rng.integers(len(a),size=n)]-avg+target))

def crps(draw,y):
    # Unbiased finite ensemble estimate using sorted pair distances.
    d=np.sort(np.asarray(draw,float));n=len(d)
    return float(np.abs(d-y).mean()-np.dot(2*np.arange(n)-n+1,d)/(n*(n-1)))

def evaluate(intervals,openings,actual,draws):
    rows=[];samples=[];rng=np.random.default_rng(426)
    for (year,week),g in actual.loc[actual.season.ge(2025)].groupby(["season","week"]):
        cut=g.gameday.min()
        tr=prior(intervals,year,week,cut);op=prior(openings,year,week,cut);history=prior(actual,year,week,cut)
        if len(tr)<1000 or len(op)<100 or len(history)<100:continue
        # Kickoff rules changed in 2024; use most recent available opening era,
        # restrict to current/prior season (no future games).
        recent=op.loc[op.season.ge(year-1)]
        if len(recent)>=100:op=recent
        opening=np.stack([op[[f"{k}_{half}" for k in OPEN]].to_numpy(float) for half in (1,2)],axis=1)
        sampler=Sampler(tr)
        for r in g.itertuples(index=False):
            ix=rng.integers(len(opening),size=draws)
            variants={"score_baseline":baseline_scores(history,r.home_team,r.away_team,draws,rng)}
            for name,units in (("context",False),("context_units",True)):
                variants[name]=np.stack([simulate(sampler,opening[i],r.home_team,r.away_team,units,rng) for i in ix])
            truth=np.array([r.home_points,r.away_points])
            for name,d in variants.items():
                a=d[:,:2];margin=a[:,0]-a[:,1];total=a.sum(axis=1)
                m=truth[0]-truth[1];t=truth.sum()
                prob=np.array([(margin<0).mean(),(margin==0).mean(),(margin>0).mean()])
                cls=0 if m<0 else 1 if m==0 else 2
                # Finite-ensemble smoothing avoids infinite log loss.
                prob=(prob*draws+.5)/(draws+1.5)
                z={"season":int(year),"week":int(week),"game_id":r.game_id,"variant":name,"actual_margin":float(m),"actual_total":float(t),
                    "pred_margin":float(margin.mean()),"pred_total":float(total.mean()),"margin_crps":crps(margin,m),"total_crps":crps(total,t),
                    "result_brier":float(np.square(prob-np.eye(3)[cls]).sum()),"result_log_loss":float(-np.log(prob[cls])),
                    "tie_prob":float(prob[1]),"actual_tie":int(m==0),"margin_80_covered":bool(np.quantile(margin,.1)<=m<=np.quantile(margin,.9)),
                    "total_80_covered":bool(np.quantile(total,.1)<=t<=np.quantile(total,.9)),
                    "pred_starts":float(d[:,4:6].sum(axis=1).mean()) if d.shape[1]>2 else np.nan,
                    "pred_snaps":float(d[:,2:4].sum(axis=1).mean()) if d.shape[1]>2 else np.nan,
                    "fallback_count":int(d[:,6].sum()) if d.shape[1]>2 else 0,
                    "zero_clock_candidates":int(d[:,7].sum()) if d.shape[1]>2 else 0,
                    "actual_starts":int(r.actual_starts),"actual_snaps":int(r.actual_snaps)}
                rows.append(z)
                samples.append(pd.DataFrame({"game_id":r.game_id,"season":year,"variant":name,"draw":np.arange(draws),"home":a[:,0],"away":a[:,1]}))
        print("REGULATION_WEEK",year,week,len(g),flush=True)
    return pd.DataFrame(rows),pd.concat(samples,ignore_index=True)

def summarize(x):
    x=x.copy();x["margin_mae"]=(x.pred_margin-x.actual_margin).abs();x["total_mae"]=(x.pred_total-x.actual_total).abs()
    rows=[]
    for (year,name),g in x.groupby(["season","variant"]):
        r={"season":int(year),"variant":name,"games":len(g)}
        for k in ["margin_mae","total_mae","margin_crps","total_crps","result_brier","result_log_loss","tie_prob","actual_tie","margin_80_covered","total_80_covered","pred_total","actual_total","pred_starts","actual_starts","pred_snaps","actual_snaps"]:
            r[k]=float(g[k].mean()) if g[k].notna().any() else None
        r["fallback_count"]=int(g.fallback_count.sum());r["zero_clock_candidates"]=int(g.zero_clock_candidates.sum())
        rows.append(r)
    return rows

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--end",type=int,required=True);ap.add_argument("--draws",type=int,default=64);ap.add_argument("--input",default="reports/half_boundary");ap.add_argument("--output-dir",default="reports/regulation_prototype");a=ap.parse_args()
    configure_cache(Path(".nfl_cache"));out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True)
    intervals=[];opens=[];actual=[];audit=[]
    for year in range(2020,a.end+1):
        s=normalize_schedule(load_nflverse_schedules([year]).to_pandas())
        s=s.loc[s.game_type.eq("REG")&s.home_score.notna()&s.away_score.notna()].copy();s["gameday"]=pd.to_datetime(s.gameday)
        z=pd.read_parquet(Path(a.input)/f"half_intervals_{year}.parquet")
        intervals.append(prepare(z,s));op=opening_pairs(z,s);opens.append(op)
        total=z.groupby("game_id")[["home_points","away_points"]].sum().reset_index()
        v=z.loc[z.kind.ne("opening")].groupby("game_id").agg(actual_starts=("kind","size"),actual_snaps=("snaps","sum")).reset_index()
        actual.append(s[["game_id","season","week","gameday","home_team","away_team"]].merge(total,on="game_id",validate="one_to_one").merge(v,on="game_id",validate="one_to_one"))
        audit.append({"season":year,"games":len(s),"paired_openings":len(op),"same_first_candidate_team_both_halves":int(op.next_home_1.eq(op.next_home_2).sum()),"opening_scoring_games":int(op[[f"{k}_{h}" for k in ("home_points","away_points") for h in (1,2)]].sum(axis=1).gt(0).sum()),"mean_start_field_first":float(op.next_field_1.mean()),"mean_start_field_second":float(op.next_field_2.mean())})
    print("OPENING_AUDIT",json.dumps(audit),flush=True)
    x,draw=evaluate(pd.concat(intervals,ignore_index=True),pd.concat(opens,ignore_index=True),pd.concat(actual,ignore_index=True),a.draws)
    r=summarize(x);x.to_csv(out/"game_predictions.csv",index=False);draw.to_parquet(out/"score_draws.parquet",index=False);pd.DataFrame(r).to_csv(out/"comparisons.csv",index=False)
    print("REGULATION_RESULTS",json.dumps(r),flush=True)
    (out/"report.json").write_text(json.dumps({"audit":audit,"results":r,"draws":a.draws,"limitations":["Regulation scores only, ties explicit; no overtime or final-score/winner claim. Candidate-start intervals are not official possessions.","Opening pairs from prior games, no actual current kickoff information; no explicit coin toss or kickoff rule model, era restriction is approximate.","Clock and field bounds enforced, but transferring observed joint tuple to another state may violate detailed NFL rules (scoring sequences, untimed downs, possession/field compatibility); no play-level or personnel simulation.","Coarse context bins and fixed donor shrinkage, team weights not learned. Baseline uses shifted historical regulation pairs, not market or validated existing production forecast.","64 draws per game default, Monte Carlo error; retrospective exploratory 2025–26 folds; no calibration or untouched future confirmation. No production promotion."]},indent=2)+"\n")
if __name__=="__main__":main()
