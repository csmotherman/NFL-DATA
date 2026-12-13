"""Conditional play-family allocation on saved regulation game scripts.

Every modeled scrimmage snap is either a dropback (including sacks and
scrambles) or a designed run. This is not an official pass/carry projection.
No current-game realized state, score or volume is used in forecasting.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import nflreadpy as nfl
from scipy.stats import binom
from data_contract import normalize_teams
from data_join_audit import play_masks
from football_drive_audit import COLS
from regulation_prototype import prior,binned
from nfl_edge import configure_cache,normalize_schedule
from schedule_loader import load_nflverse_schedules

def observed(raw,half,schedule):
    p=raw.loc[raw.season_type.eq("REG")&raw.game_id.isin(schedule.game_id)].copy()
    m=play_masks(p)
    p["scrim"]=m["scrimmage"].fillna(False)
    p["db"]=m["dropback"].fillna(False)
    p["run"]=m["designed_rush"].fillna(False)
    if not (p.scrim.astype(int)==p.db.astype(int)+p.run.astype(int)).all():raise ValueError("Unclassified scrimmage snap")
    legal=p.scrim|p.play_type.isin(["punt","field_goal","qb_kneel","qb_spike"])
    keys=["game_id","fixed_drive"]
    st=p.loc[legal&p.fixed_drive.notna()&p.posteam.notna()].sort_values(["game_id","play_id"]).groupby(keys,sort=False).head(1)
    st=st[keys+["play_id"]].rename(columns={"play_id":"start_play_id"})
    counts=p.loc[p.fixed_drive.notna()].groupby(keys)[["scrim","db","run"]].sum().reset_index()
    h=half.loc[half.kind.ne("opening")].merge(st,on=["game_id","start_play_id"],how="left",validate="one_to_one").merge(counts,on=keys,how="left",validate="one_to_one")
    if h[["scrim","db","run"]].isna().any().any():raise ValueError("Unmatched drive count")
    if not h.scrim.eq(h.snaps).all():raise ValueError("Drive snap reconciliation mismatch")
    h=h.merge(schedule[["game_id","gameday","home_team","away_team"]],on="game_id",validate="many_to_one")
    h["gameday"]=pd.to_datetime(h.gameday)
    h["opponent"]=h.away_team.where(h.start_team.eq(h.home_team),h.home_team)
    # Independent game/team regulation totals from the actual snap actor.
    a=p.loc[p.scrim&p.qtr.between(1,4),["game_id","posteam","db","run"]].rename(columns={"posteam":"team"})
    a=normalize_teams(a).groupby(["game_id","team"])[["db","run"]].sum().reset_index()
    b=h.groupby(["game_id","start_team"])[["db","run"]].sum().reset_index().rename(columns={"start_team":"team"})
    check=a.merge(b,on=["game_id","team"],how="outer",suffixes=("_raw","_drive"),validate="one_to_one")
    good=check.db_raw.eq(check.db_drive)&check.run_raw.eq(check.run_drive)
    excluded=set(check.loc[~good,"game_id"])
    h=h.loc[~h.game_id.isin(excluded)].copy()
    truth=a.loc[~a.game_id.isin(excluded)].merge(schedule[["game_id","season","week","gameday","home_team","away_team"]],on="game_id",validate="many_to_one")
    truth["gameday"]=pd.to_datetime(truth.gameday)
    return h,truth,{"games":len(schedule),"excluded_games":len(excluded),"intervals":len(h),"team_games":len(truth)}

def rate_table(h,keys):
    z=h.groupby(keys,observed=True)[["db","scrim"]].sum()
    return {k if isinstance(k,tuple) else (k,):(float(r.db),float(r.scrim)) for k,r in z.iterrows()}

def enrich(x,clock,field,lead):
    z=x.copy()
    z["cb"],z["fb"],z["lb"]=binned(z[clock],z[field],z[lead])
    return z

class Profiles:
    def __init__(self,h):
        self.league=float(h.db.sum()/h.scrim.sum())
        h=enrich(h,"start_clock","start_field","start_lead")
        self.tables={tuple(k):rate_table(h,k) for k in (["lb"],["lb","cb"],["lb","cb","fb"])}
        # Prior eight team games by offense and defense separately.
        self.units={}
        for side in ("start_team","opponent"):
            q=h[[side,"game_id","gameday"]].drop_duplicates().sort_values(["gameday","game_id"])
            q=q.groupby(side).tail(8)
            g=h.merge(q[[side,"game_id"]],on=[side,"game_id"],validate="many_to_one")
            self.units[side]=rate_table(g,[side])
        q=h[["start_team","game_id","gameday"]].drop_duplicates().sort_values(["gameday","game_id"]).groupby("start_team").tail(3)
        self.recent=rate_table(h.merge(q[["start_team","game_id"]],on=["start_team","game_id"],validate="many_to_one"),["start_team"])
    def probability(self,e,home,away):
        z=enrich(e,"clock","field","lead")
        p=np.full(len(z),self.league)
        for keys,strength in ((["lb"],150),(["lb","cb"],100),(["lb","cb","fb"],100)):
            v=np.array([self.tables[tuple(keys)].get(tuple(k),(0,0)) for k in z[keys].itertuples(index=False,name=None)])
            p=(v[:,0]+strength*p)/(v[:,1]+strength)
        def dev(side,teams):
            v=np.array([self.units[side].get((t,),(0,0)) for t in teams])
            return (v[:,0]-self.league*v[:,1])/(v[:,1]+200)
        off=z.offense.to_numpy();de=np.where(off==home,away,home)
        v=np.array([self.recent.get((t,),(0,0)) for t in off])
        constant=(v[:,0]+40*self.league)/(v[:,1]+40)
        return {"recent_share":constant,"context":p,"context_units":np.clip(p+dev("start_team",off)+.25*dev("opponent",de),.01,.99)}

def aggregate(e,n,db,home,away):
    if not np.all((db>=0)&(db<=e.snaps.to_numpy())):raise ValueError("Invalid dropback counts")
    a=np.zeros((n,4))
    for i,team in enumerate((home,away)):
        m=e.offense.eq(team).to_numpy();idx=e.draw.to_numpy()[m].astype(int)
        np.add.at(a[:,2*i],idx,db[m])
        np.add.at(a[:,2*i+1],idx,e.snaps.to_numpy()[m]-db[m])
    return a

def metrics(a,w,y):
    row={}
    for i,name in enumerate(("home_db","home_run","away_db","away_run")):
        d=a[:,i];t=y[i]
        row[name+"_mae"]=float(abs(w@d-t))
        row[name+"_crps"]=float(w@abs(d-t)-.5*(w@abs(d[:,None]-d[None,:])@w))
        row[name+"_bias"]=float(w@d-t)
    row["family_mae"]=float(np.mean([row[k+"_mae"] for k in ("home_db","home_run","away_db","away_run")]))
    row["family_crps"]=float(np.mean([row[k+"_crps"] for k in ("home_db","home_run","away_db","away_run")]))
    v=a/10.;u=y/10.
    row["joint_energy"]=float(w@np.linalg.norm(v-u,axis=1)-.5*(w@np.linalg.norm(v[:,None,:]-v[None,:,:],axis=2)@w))
    return row

def evaluate(h,truth,paths,events):
    rows=[];saved=[];rng=np.random.default_rng(42)
    for (year,week),g in truth.loc[truth.season.ge(2025)].groupby(["season","week"]):
        cut=g.gameday.min();tr=prior(h,year,week,cut)
        tr=tr.loc[tr.source_drive_eligible&tr.start_state_valid&tr.clock_order_valid&tr.scrim.gt(0)]
        if len(tr)<1000:raise ValueError("Insufficient historical intervals")
        profiles=Profiles(tr)
        hist=prior(truth,year,week,cut);hist=hist.loc[hist.season.ge(year-1)]
        for gid,t in g.groupby("game_id"):
            if len(t)!=2:raise ValueError("Expected two actual team rows")
            home=t.home_team.iloc[0];away=t.away_team.iloc[0]
            y=t.set_index("team").loc[[home,away],["db","run"]].to_numpy(float).ravel()
            p=paths.loc[paths.game_id.eq(gid)].sort_values("draw")
            e=events.loc[events.game_id.eq(gid)].sort_values(["draw","sequence"])
            n=len(p)
            if n!=64 or not np.array_equal(p.draw.to_numpy(),np.arange(n)) or not e.offense.isin([home,away]).all():raise ValueError("Invalid path support")
            w=p.hybrid_weight.to_numpy(float)
            if not np.isclose(w.sum(),1.) or (w<0).any():raise ValueError("Invalid path weights")
            # Standalone historical baseline samples whole past team count pairs,
            # from the team's last eight appearances. It has no game-script link.
            b=[]
            for team in (home,away):
                a=hist.loc[hist.team.eq(team)].sort_values(["gameday","game_id"]).tail(8)
                if a.empty:raise ValueError("No recent team games")
                b.append(a[["db","run"]].to_numpy(float)[rng.integers(len(a),size=n)])
            base=np.column_stack(b)
            variants={"historical_counts":(base,np.full(n,1/n))}
            u=rng.uniform(1e-9,1-1e-9,size=len(e))
            probs=profiles.probability(e,home,away)
            for name,q in probs.items():
                db=binom.ppf(u,e.snaps.to_numpy(float),np.clip(q,.01,.99)).astype(int)
                a=aggregate(e,n,db,home,away)
                if not np.array_equal(a[:,0]+a[:,1],p.home_snaps.to_numpy()) or not np.array_equal(a[:,2]+a[:,3],p.away_snaps.to_numpy()):raise ValueError("Simulated family volume mismatch")
                variants[name]=(a,w)
                if name=="context_units":
                    variants["context_units_unweighted"]=(a,np.full(n,1/n))
                v=pd.DataFrame(a,columns=["home_db","home_run","away_db","away_run"]);v["game_id"]=gid;v["season"]=year;v["variant"]=name;v["draw"]=np.arange(n);v["weight"]=w;saved.append(v)
            for name,(a,q) in variants.items():
                rows.append({"season":int(year),"week":int(week),"game_id":gid,"variant":name,**metrics(a,q,y)})
        print("FAMILY_VOLUME_WEEK",year,week,g.game_id.nunique(),flush=True)
    return pd.DataFrame(rows),pd.concat(saved,ignore_index=True)

def summarize(x):
    rng=np.random.default_rng(42);rows=[]
    for year,g in x.groupby("season"):
        base=g.loc[g.variant.eq("recent_share")].set_index("game_id")
        for name,v in g.groupby("variant"):
            v=v.set_index("game_id")
            if set(v.index)!=set(base.index):raise ValueError("Unmatched games")
            r={"season":int(year),"variant":name,"games":len(v)}
            for k in v.select_dtypes(include="number").columns:
                if k not in ("season","week"):r[k]=float(v[k].mean())
            for k in ("family_mae","family_crps","joint_energy"):
                d=(v[k]-base.reindex(v.index)[k]).to_numpy()
                ix=rng.integers(len(d),size=(1000,len(d)))
                r[k+"_delta_vs_recent_share_95"]=np.quantile(d[ix].mean(axis=1),[.025,.975]).tolist()
            rows.append(r)
    return rows

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--end",type=int,required=True);ap.add_argument("--output",default="reports/script_family_volume");a=ap.parse_args()
    configure_cache(Path(".nfl_cache"));out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    hs=[];ts=[];audits=[]
    for year in range(2020,a.end+1):
        s=normalize_schedule(load_nflverse_schedules([year]).to_pandas())
        s=s.loc[s.game_type.eq("REG")&s.home_score.notna()&s.away_score.notna()]
        p=nfl.load_pbp([year]).select(COLS).to_pandas()
        z=pd.read_parquet(f"reports/half_boundary/half_intervals_{year}.parquet")
        h,t,r=observed(p,z,s);r["season"]=year;hs.append(h);ts.append(t);audits.append(r)
        print("FAMILY_VOLUME_AUDIT",json.dumps(r),flush=True)
    h=pd.concat(hs,ignore_index=True);t=pd.concat(ts,ignore_index=True)
    p=pd.read_parquet("reports/hybrid_script/path_summaries.parquet");e=pd.read_parquet("reports/hybrid_script/interval_events.parquet")
    x,d=evaluate(h,t,p,e);r=summarize(x)
    x.to_parquet(out/"game_metrics.parquet",index=False);d.to_parquet(out/"family_draws.parquet",index=False);pd.DataFrame(r).to_csv(out/"comparisons.csv",index=False)
    h.to_parquet(out/"historical_family_intervals.parquet",index=False)
    (out/"report.json").write_text(json.dumps({"audits":audits,"results":r,"limitations":["Analytical scrimmage families, not official pass/rush attempts. Drive-start context approximates all snaps inside an interval, not actual down/distance or evolving intra-drive state.","Binomial allocation conditional on simulated snaps, no player participation, no independent score/yardage reconciliation. Team residual effects unadjusted and fixed shrinkage exploratory.","Historical baseline samples each team's prior paired count vectors independently across teams. All script variants share paths and uniforms; hybrid vs unweighted uses same draws. Earlier dates/weeks only.","Games with mismatched raw vs candidate team totals excluded and reported. Historical source versions not archived; 64 paths, repeated retrospective sample; no overtime or promotion."]},indent=2)+"\n")
    print("FAMILY_VOLUME_RESULTS",json.dumps(r),flush=True)
if __name__=="__main__":main()
