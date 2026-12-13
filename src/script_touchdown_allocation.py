"""Score-constrained touchdown decomposition on archived game paths.

Classify observed six-point scoring events, then sample complete TD-count
vectors conditional on exact interval points. Opening intervals are kept
separate. No inference that seven points necessarily means an offensive TD.
Allocate identifiable TDs to saved player completion/run capacity; report
unallocated mass rather than silently creating impossible touchdowns.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import nflreadpy as nfl
from football_drive_audit import COLS,scoring_ledger
from football_facts import CORE
from data_join_audit import play_masks
from data_contract import normalize_teams
from regulation_prototype import prior
from script_player_allocation import OTHER,UNKNOWN,crps
from nfl_edge import configure_cache,normalize_schedule
from schedule_loader import load_nflverse_schedules

# Count only touchdown events whose scoring-side delta is six. Other score
# increments remain in the residual points ledger, never forced into a TD.
CATS=("pass_td","run_td","other_td")
VECTOR=[side+"_"+cat for side in ("for","against") for cat in CATS]
KEY=["game_id","team"]

def ledger(raw,s,half):
    p=raw.loc[raw.season_type.eq("REG")&raw.game_id.isin(s.game_id)&raw.qtr.between(1,4)].copy()
    p=scoring_ledger(p)
    if p.duplicated(["game_id","play_id"]).any():raise ValueError("Duplicate score event key")
    p=normalize_teams(p.rename(columns={"posteam":"team","defteam":"opponent_team"}))
    m=play_masks(p);p["half"]=np.where(p.qtr.le(2),1,2)
    p["is_pass"]=(m["target"]&p.complete_pass.eq(1)).fillna(False)
    p["is_run"]=m["designed_rush"].fillna(False)
    # Only matching six-point events can be identified TDs; classify other
    # six-point events separately, including QB scrambles and returns.
    for side in ("home","away"):
        six=p[side+"_delta"].eq(6).fillna(False)
        off=p.team.eq(p[side+"_team"]).fillna(False)
        p[side+"_pass_td"]=(six&off&p.is_pass).astype(int)
        p[side+"_run_td"]=(six&off&p.is_run).astype(int)
        p[side+"_other_td"]=(six&~(off&(p.is_pass|p.is_run))).astype(int)
    rows=[]
    for (gid,h),g in half.groupby(["game_id","half"]):
        a=p.loc[p.game_id.eq(gid)&p.half.eq(h)].sort_values("play_id")
        if a.empty:raise ValueError("Missing half")
        home=s.loc[s.game_id.eq(gid),"home_team"].iloc[0]
        for r in g.itertuples(index=False):
            v=a
            if pd.notna(r.start_play_id):v=v.loc[v.play_id.ge(r.start_play_id)]
            if pd.notna(r.next_start_play_id):v=v.loc[v.play_id.lt(r.next_start_play_id)]
            if not np.isclose(v.home_delta.sum(),r.home_points) or not np.isclose(v.away_delta.sum(),r.away_points):raise ValueError("Interval points changed")
            hs=np.array([v["home_"+k].sum() for k in CATS],int)
            aw=np.array([v["away_"+k].sum() for k in CATS],int)
            if 6*hs.sum()>r.home_points or 6*aw.sum()>r.away_points:raise ValueError("TD points exceed score")
            home_first=r.kind=="opening" or r.start_team==home
            pf,pa=(r.home_points,r.away_points) if home_first else (r.away_points,r.home_points)
            x=np.r_[hs,aw] if home_first else np.r_[aw,hs]
            rows.append(dict(game_id=gid,season=r.season,week=r.week,half=h,kind=r.kind,start_team=r.start_team,points_for=pf,points_against=pa,snaps=r.snaps,**dict(zip(VECTOR,x)),**{"home_"+k:int(n) for k,n in zip(CATS,hs)},**{"away_"+k:int(n) for k,n in zip(CATS,aw)}))
    z=pd.DataFrame(rows).merge(s[["game_id","gameday","home_team","away_team"]],on="game_id",validate="many_to_one")
    z["gameday"]=pd.to_datetime(z.gameday)
    # Compare against independent full-game scoring-event counts.
    for side in ("home","away"):
        cols=[side+"_"+k for k in CATS]
        if not z.groupby("game_id")[cols].sum().sort_index().equals(p.groupby("game_id")[cols].sum().sort_index()):
            raise ValueError("Touchdown partition mismatch")
    return z

class Composition:
    def __init__(self,h):
        self.pools={}
        for key,v in h.groupby(["kind","points_for","points_against"]):
            self.pools[key]=v[VECTOR+["snaps"]].to_numpy(float)
        self.fallback=0
    def draw(self,kind,pf,pa,snaps,rng):
        if pf<6 and pa<6:return np.zeros(6,int)
        a=self.pools.get((kind,pf,pa))
        if a is None:
            # Exact score only; pooling terminal/continuation is permitted,
            # but opening vs offensive intervals never mixed.
            groups=[v for (k,x,y),v in self.pools.items() if x==pf and y==pa and (k=="opening")== (kind=="opening")]
            if groups:a=np.concatenate(groups)
        if a is None:
            self.fallback+=1;return np.zeros(6,int)
        if kind!="opening":
            # A scoring play requires a snap for pass/run TDs, even if the
            # interval also contains other scoring plays.
            a=a[(a[:,0]+a[:,1]<=snaps)&(a[:,3]+a[:,4]==0)]
            if not len(a):
                self.fallback+=1;return np.zeros(6,int)
            w=np.exp(-abs(a[:,6]-snaps)/5)
        else:w=np.ones(len(a))
        v=a[rng.choice(len(a),p=w/w.sum()),:6].astype(int)
        if 6*v[:3].sum()>pf or 6*v[3:].sum()>pa:raise ValueError("Score capacity")
        return v

def allocate_td(capacity,td,rng):
    capacity=np.asarray(capacity,int)
    if (capacity<0).any() or td<0:raise ValueError("Invalid capacity")
    n=min(int(td),int(capacity.sum()))
    slots=np.repeat(np.arange(len(capacity)),capacity)
    selected=rng.choice(slots,size=n,replace=False) if n else np.array([],int)
    d=np.bincount(selected,minlength=len(capacity))
    if (d>capacity).any() or d.sum()+td-n!=td:raise ValueError("TD allocation mismatch")
    return d,int(td-n)

def evaluate(z,paths,events,execution,player,family):
    ex=execution.loc[execution.metric.isin(["receptions","target_completions"])]
    player=player.loc[player.variant.eq("shared_game")&player.population.eq("designed_rushes")]
    family=family.loc[family.variant.eq("context_units")]
    actual=z.groupby("game_id")[[side+"_"+k for side in ("home","away") for k in CATS]].sum()
    games=z[["game_id","season","week","gameday","home_team","away_team"]].drop_duplicates()
    rows=[];saved=[];audits=[]
    for (year,week),g in games.loc[games.game_id.isin(paths.game_id)].groupby(["season","week"]):
        h=prior(z,year,week,g.gameday.min());model=Composition(h)
        for r in g.itertuples(index=False):
            p=paths.loc[paths.game_id.eq(r.game_id)].sort_values("draw")
            e=events.loc[events.game_id.eq(r.game_id)].sort_values(["draw","sequence"])
            f=family.loc[family.game_id.eq(r.game_id)].sort_values("draw")
            n=len(p);w=p.hybrid_weight.to_numpy(float)
            if n!=64 or not np.allclose(w,f.weight.to_numpy(float)):raise ValueError("Invalid path support")
            seed=42+sum((i+1)*ord(c) for i,c in enumerate(r.game_id));rng=np.random.default_rng(seed)
            d=np.zeros((n,2,3),int)
            for i in range(n):
                for half in (1,2):
                    # Opening points are home/away oriented.
                    pf=p.iloc[i][f"opening_{half}_home_points"];pa=p.iloc[i][f"opening_{half}_away_points"]
                    d[i]+=model.draw("opening",pf,pa,0,rng).reshape(2,3)
            for t in e.itertuples(index=False):
                v=model.draw("terminal" if t.terminal else "continuation",t.points_for,t.points_against,t.snaps,rng).reshape(2,3)
                d[t.draw]+=v if t.offense==r.home_team else v[::-1]
            scores=p[["home_h1","away_h1"]].to_numpy()+p[["home_h2","away_h2"]].to_numpy()
            if (6*d.sum(axis=2)>scores).any():raise ValueError("Path scoring capacity")
            for i,team in enumerate((r.home_team,r.away_team)):
                side="home" if i==0 else "away"
                y=actual.loc[r.game_id,[side+"_"+k for k in CATS]].to_numpy(float)
                hist=h.loc[(h.home_team.eq(team)|h.away_team.eq(team))]
                a=hist.groupby(["game_id","home_team","away_team","gameday"])[[s+"_"+k for s in ("home","away") for k in CATS]].sum().reset_index().sort_values(["gameday","game_id"]).tail(8)
                base=np.where(a.home_team.eq(team).to_numpy()[:,None],a[["home_"+k for k in CATS]],a[["away_"+k for k in CATS]])
                if not len(base):raise ValueError("No historical scoring baseline")
                b=base[rng.integers(len(base),size=n)]
                for name,v,q in (("history",b,np.full(n,1/n)),("script",d[:,i],w)):
                    for j,k in enumerate(CATS):
                        rows.append(dict(season=int(year),game_id=r.game_id,team=team,metric=k,variant=name,actual=float(y[j]),pred=float(q@v[:,j]),mae=float(abs(q@v[:,j]-y[j])),crps=crps(v[:,j].astype(float),q,y[j])))
                caps={}
                for metric in ("receptions","target_completions"):
                    t=ex.loc[ex.game_id.eq(r.game_id)&ex.team.eq(team)&ex.metric.eq(metric)]
                    caps[metric]=t.pivot(index="draw",columns="actor_id",values="value").sort_index()
                t=player.loc[player.game_id.eq(r.game_id)&player.team.eq(team)]
                caps["designed_rushes"]=t.pivot(index="draw",columns="actor_id",values="opportunities").sort_index()
                if any(len(v)!=n or v.isna().any().any() for v in caps.values()):raise ValueError("Missing player capacity")
                if not np.array_equal(caps["receptions"].sum(axis=1),caps["target_completions"].sum(axis=1)):raise ValueError("Passing capacity mismatch")
                short=np.zeros((n,2),int)
                for metric,cat in (("receptions",0),("target_completions",0),("designed_rushes",1)):
                    cap=caps[metric]
                    a=[];u=[]
                    for j,k in enumerate(d[:,i,cat]):
                        x,l=allocate_td(cap.iloc[j].to_numpy(),k,rng);a.append(x);u.append(l)
                    if metric=="target_completions" and not np.array_equal(short[:,0],u):raise ValueError("QB/receiver TD mismatch")
                    short[:,cat]=u
                    t=pd.DataFrame(a,columns=cap.columns);t["draw"]=np.arange(n)
                    t=t.melt(id_vars="draw",var_name="actor_id",value_name="touchdowns");t["game_id"]=r.game_id;t["team"]=team;t["role"]=metric;saved.append(t)
                audits.append(dict(season=int(year),game_id=r.game_id,team=team,pass_td=float(w@d[:,i,0]),run_td=float(w@d[:,i,1]),unallocated_pass=float(w@short[:,0]),unallocated_run=float(w@short[:,1]),unclassified_points=float(w@(scores[:,i]-6*d[:,i].sum(axis=1)))))
        print("TD_WEEK",year,week,len(g),"fallback",model.fallback,flush=True)
    return pd.DataFrame(rows),pd.concat(saved,ignore_index=True),pd.DataFrame(audits)

def summarize(x):
    rng=np.random.default_rng(42);rows=[]
    for (year,metric),g in x.groupby(["season","metric"]):
        p=g.pivot(index=KEY,columns="variant",values=["mae","crps"])
        for loss in ("mae","crps"):
            d=(p[loss].script-p[loss].history).groupby(level="game_id").agg(["sum","count"])
            ix=rng.integers(len(d),size=(1000,len(d)))
            boot=d["sum"].to_numpy()[ix].sum(axis=1)/d["count"].to_numpy()[ix].sum(axis=1)
            rows.append(dict(season=int(year),metric=metric,loss=loss,n=len(p),history=float(p[loss].history.mean()),script=float(p[loss].script.mean()),delta_95=np.quantile(boot,[.025,.975]).tolist()))
    return rows

def main():
    p=argparse.ArgumentParser();p.add_argument("--end",type=int,required=True);a=p.parse_args()
    configure_cache(Path(".nfl_cache"));out=Path("reports/td_allocation");out.mkdir(parents=True,exist_ok=True)
    fs=[]
    for year in range(2020,a.end+1):
        s=normalize_schedule(load_nflverse_schedules([year]).to_pandas());s=s.loc[s.game_type.eq("REG")&s.home_score.notna()&s.away_score.notna()]
        raw=nfl.load_pbp([year]).select(list(dict.fromkeys(COLS+CORE))).to_pandas()
        z=ledger(raw,s,pd.read_parquet(f"reports/half_boundary/half_intervals_{year}.parquet"));fs.append(z)
        print("TD_AUDIT",year,len(z),flush=True)
    z=pd.concat(fs,ignore_index=True)
    x,d,audit=evaluate(z,pd.read_parquet("reports/hybrid_script/path_summaries.parquet"),pd.read_parquet("reports/hybrid_script/interval_events.parquet"),pd.read_parquet("reports/script_execution/execution_draws.parquet"),pd.read_parquet("reports/script_player/player_draws.parquet"),pd.read_parquet("reports/script_family_volume/family_draws.parquet"))
    r=summarize(x);x.to_parquet(out/"metrics.parquet",index=False);d.to_parquet(out/"player_td_draws.parquet",index=False);audit.to_csv(out/"allocation_audit.csv",index=False);pd.DataFrame(r).to_csv(out/"comparisons.csv",index=False)
    totals=audit.groupby("season")[["pass_td","run_td","unallocated_pass","unallocated_run","unclassified_points"]].sum().reset_index().to_dict("records")
    (out/"report.json").write_text(json.dumps({"results":r,"allocation":totals,"limitations":["Six-point scoring events classified by observed play family; other TDs include scrambles, return/defensive and unmodeled offensive TDs. Residual points include field goals, conversions, safeties and unknown composition. Exact score constraint, not full scoring-play feasibility.","Opening score events retained; unseen/incompatible score compositions fall back to zero classified TDs. Player allocation proportional to simulated completion/run capacity, not goal-line role; QB and receiver TD counts match in aggregate only. Unallocated TD mass explicitly reported. No player TD accuracy claim yet.","Historical execution and opportunities use older QB allocation; no updated depth chart paths in this test. 64 paths, repeated retrospective folds, no production."]},indent=2)+"\n")
    print("TD_RESULTS",json.dumps(r),flush=True);print("TD_CAPACITY",json.dumps(totals),flush=True)
if __name__=="__main__":main()
