"""Exact-clock-feasible joint candidate interval forecasts with team mixtures.

Historical half partitions are the input. The terminal event is a joint label,
not a predictor. The current observed start state is conditional information.
No independent sampling of scores, possession, or field position.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from nfl_edge import configure_cache,normalize_schedule
from schedule_loader import load_nflverse_schedules

VECTOR=["points_for","points_against","elapsed","terminal","next_field","same_offense","snaps"]
SCALE=np.array([7.,7.,180.,1.,50.,1.,6.])
def prepare(z,schedule):
    z=z.sort_values(["game_id","half","kind","start_play_id"]).copy()
    # Sort candidate rows by actual play order (opening sorts separately).
    x=z.loc[z.kind.ne("opening")].sort_values(["game_id","half","start_play_id"]).copy()
    g=x.groupby(["game_id","half"],sort=False)
    next_valid=g.start_state_valid.shift(-1).eq(True)
    term=x.kind.eq("terminal")
    x["terminal"]=term.astype(float)
    x["same_offense"]=x.start_team.eq(x.next_team).astype(float).where(~term,0)
    x["next_field"]=x.next_field.where(~term,0)
    eligible=x.start_state_valid&x.source_drive_eligible&x.clock_order_valid&(term|next_valid)
    eligible &= x.start_clock.between(0,1800)&x.start_field.between(1,100)&x.points_for.ge(0)&x.points_against.ge(0)
    eligible &= term | (x.elapsed.gt(0)&x.elapsed.le(x.start_clock)&x.next_field.between(1,100))
    eligible &= x[VECTOR+["start_lead"]].notna().all(axis=1)
    x=x.loc[eligible].copy()
    s=schedule[["game_id","gameday","home_team","away_team"]].copy()
    s["gameday"]=pd.to_datetime(s.gameday)
    x=x.merge(s,on="game_id",validate="many_to_one")
    if not (x.start_team.eq(x.home_team)|x.start_team.eq(x.away_team)).all():raise ValueError("Unknown start team")
    x["opponent_team"]=x.away_team.where(x.start_team.eq(x.home_team),x.home_team)
    return x

def feasible(term,elapsed,clock):
    # Terminal intervals end at the current half boundary. Continuations must
    # consume positive clock and cannot exceed the time remaining.
    return term | ((elapsed>0)&(elapsed<=clock))

class Donors:
    def __init__(self,train):
        self.v=train[VECTOR].to_numpy(float)
        self.clock=train.start_clock.to_numpy(float)
        self.field=train.start_field.to_numpy(float)
        self.lead=train.start_lead.to_numpy(float)
        self.half=train.half.to_numpy()
        self.off=train.start_team.to_numpy()
        self.de=train.opponent_team.to_numpy()
        self.term=self.v[:,3].astype(bool)
        self.elapsed=self.v[:,2]
        self.by_off={k:np.flatnonzero(self.off==k) for k in np.unique(self.off)}
        self.by_def={k:np.flatnonzero(self.de==k) for k in np.unique(self.de)}
    def draw(self,r,rng,n=96):
        ok=feasible(self.term,self.elapsed,float(r.start_clock))
        # Continuous context kernel; exact clock constraint is a hard mask.
        # Fixed scales are exploratory, not fitted to held-out data.
        clock_scale=max(30.,.25*float(r.start_clock))
        dist=np.abs(self.clock-r.start_clock)/clock_scale+np.abs(self.field-r.start_field)/18.+np.abs(self.lead-r.start_lead)/10.
        dist+=.35*(self.half!=r.half)
        w=np.exp(-np.minimum(dist,50.))*ok
        if not w.sum()>0:raise ValueError("No feasible donor")
        p=w/w.sum()
        # Same contextual weights inside each historical unit, shrunk to the
        # league context distribution by effective sample size.
        mix=p.copy()
        for ids in (self.by_off.get(r.start_team,[]),self.by_def.get(r.opponent_team,[])):
            if not len(ids):continue
            q=w[ids];total=q.sum()
            if total<=0:continue
            ess=total**2/np.square(q).sum()
            a=.25*ess/(ess+40.)
            mix-=a*p
            mix[ids]+=a*q/total
        # Common uniforms reduce Monte Carlo variation between variants.
        u=rng.random(n)
        out={}
        for name,prob in (("context",p),("context_units",mix)):
            if (prob<0).any() or not np.isclose(prob.sum(),1.):raise ValueError("Invalid mixture")
            idx=np.minimum(np.searchsorted(np.cumsum(prob),u,side="right"),len(prob)-1)
            d=self.v[idx].copy()
            # Terminal elapsed time is deterministic given current start clock.
            d[d[:,3]==1,2]=r.start_clock
            if not feasible(d[:,3].astype(bool),d[:,2],r.start_clock).all():raise ValueError("Infeasible interval")
            out[name]=d
        return out

def scoring(draws,actual):
    d=draws/SCALE;y=actual/SCALE
    n=d.shape[1]
    obs=np.linalg.norm(d-y[:,None,:],axis=2).mean(axis=1)
    pair=np.zeros(len(d))
    for i in range(n-1):
        pair+=np.linalg.norm(d[:,i,None,:]-d[:,i+1:,:],axis=2).sum(axis=1)
    def events(a):
        return np.stack([(a[...,0]>0)&(a[...,2]>=180),(a[...,3]==1),
            (a[...,3]==1)&(a[...,0]>0),(a[...,3]==0)&(a[...,4]>=80)&(a[...,0]==0),
            (a[...,1]>0)&(a[...,2]<=60)],axis=-1)
    p=events(draws).mean(axis=1);truth=events(actual)
    return obs-pair/(n*(n-1)),np.square(p-truth).mean(axis=1),np.square(p[:,1]-truth[:,1]),p[:,1]

def evaluate(x):
    rows=[];rng=np.random.default_rng(42)
    for (year,week),test in x.loc[x.season.ge(2023)].groupby(["season","week"]):
        cut=test.gameday.min()
        train=x.loc[x.gameday.lt(cut)&x.season.ge(year-3)&((x.season<year)|(x.season.eq(year)&x.week.lt(week)))]
        if len(train)<1000:continue
        donor=Donors(train)
        for start in range(0,len(test),256):
            t=test.iloc[start:start+256]
            draws=[donor.draw(r,rng) for r in t.itertuples(index=False)]
            for name in ("context","context_units"):
                d=np.stack([a[name] for a in draws])
                e,b,tb,tp=scoring(d,t[VECTOR].to_numpy(float))
                z=t[["season","week","game_id","half","start_play_id","terminal","start_clock"]].copy()
                z["variant"]=name;z["energy"]=e;z["compound_brier"]=b;z["terminal_brier"]=tb;z["terminal_pred"]=tp
                rows.append(z)
    return pd.concat(rows,ignore_index=True)

def summarize(x):
    rng=np.random.default_rng(5);rows=[]
    for (year,metric),g in (( (year,m),g) for year,g in x.groupby("season") for m in ("energy","compound_brier","terminal_brier")):
        a=g.groupby(["game_id","variant"])[metric].agg(["sum","count"]).unstack("variant")
        n=a["count"]["context"].to_numpy()
        if not np.array_equal(n,a["count"]["context_units"].to_numpy()):raise ValueError("Unmatched forecast rows")
        d=(a["sum"]["context_units"]-a["sum"]["context"]).to_numpy()
        ix=rng.integers(0,len(n),size=(1000,len(n)))
        boot=d[ix].sum(axis=1)/n[ix].sum(axis=1)
        rows.append({"season":int(year),"metric":metric,"intervals":int(n.sum()),"games":len(n),
            "context":float(a["sum"]["context"].sum()/n.sum()),"context_units":float(a["sum"]["context_units"].sum()/n.sum()),
            "delta":float(d.sum()/n.sum()),"game_bootstrap_95":[float(v) for v in np.quantile(boot,[.025,.975])]})
    return rows

def main():
    p=argparse.ArgumentParser();p.add_argument("--end",type=int,required=True);p.add_argument("--input",default="reports/half_boundary");p.add_argument("--output-dir",default="reports/matchup_joint");a=p.parse_args()
    configure_cache(Path(".nfl_cache"));out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True)
    fs=[];audit=[]
    for year in range(2020,a.end+1):
        s=normalize_schedule(load_nflverse_schedules([year]).to_pandas())
        s=s.loc[s.game_type.eq("REG")&s.home_score.notna()&s.away_score.notna()]
        z=pd.read_parquet(Path(a.input)/f"half_intervals_{year}.parquet")
        x=prepare(z,s);fs.append(x);audit.append({"season":year,"candidate_intervals":int(z.kind.ne("opening").sum()),"eligible":len(x),"terminal":int(x.terminal.sum())})
    x=pd.concat(fs,ignore_index=True);loss=evaluate(x);r=summarize(loss)
    loss.to_parquet(out/"paired_losses.parquet",index=False);pd.DataFrame(r).to_csv(out/"comparisons.csv",index=False)
    print("MATCHUP_JOINT_COVERAGE",json.dumps(audit),flush=True);print("MATCHUP_JOINT_RESULTS",json.dumps(r),flush=True)
    (out/"report.json").write_text(json.dumps({"audit":audit,"results":r,"source_run":49077659506,"limitations":["Actual candidate start state is conditional input, not a pregame forecast. Donors from prior three seasons and earlier completed weeks; current game never enters.","Terminal intervals use exact remaining clock; continuations positive and no greater than clock remaining. Does not guarantee exact snap-count, field-position or scoring feasibility; coarse historical outcome transfers still need rules.","Team mixtures use contextual historical same-offense and opponent-defense donors, not causal or opponent-adjusted strength effects. Fixed kernel scales and mixture shrinkage are exploratory.","No opening, overtime, personnel, play-level events or whole-game simulation. Game bootstrap ignores serial dependence and repeated model selection. No production promotion."]},indent=2)+"\n")
if __name__=="__main__":main()
