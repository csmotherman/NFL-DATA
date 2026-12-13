"""Replay verified regulation draws and evaluate complete candidate-interval paths.

Replay must exactly reproduce archived final score pairs, draw by draw.
Anchor weights select whole paths; never modify a path's events or scores.
Observed interval counts are not official NFL possession counts.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from regulation_prototype import Sampler,simulate,opening_pairs,prior,OPEN
from regulation_adaptation import AdaptedSampler,scoring_profiles,matchup_theta
from matchup_joint_research import prepare
from hybrid_anchor_research import anchor_weights
from nfl_edge import configure_cache,normalize_schedule
from schedule_loader import load_nflverse_schedules

VECTOR=["home_h1","away_h1","home_h2","away_h2","home_snaps","away_snaps","home_starts","away_starts"]
SCALE=np.array([10.,10.,10.,10.,12.,12.,2.,2.])

class Recorder:
    def __init__(self,sampler):
        self.sampler=sampler;self.records=[]
    def draw(self,clock,field,lead,half,off,de,units,rng):
        d,f=self.sampler.draw(clock,field,lead,half,off,de,units,rng)
        self.records.append((half,off,clock,field,lead,*d.tolist()))
        return d,f

def record_path(sampler,opening,home,away,rng):
    rec=Recorder(sampler);result=simulate(rec,opening,home,away,False,rng)
    # Opening scores oriented home/away; interval points oriented offense/defense.
    points=opening[:,3:5].copy()
    for half,off,clock,field,lead,pf,pa,elapsed,terminal,next_field,same,snaps in rec.records:
        side=0 if off==home else 1
        points[half-1,side]+=pf;points[half-1,1-side]+=pa
    if not np.array_equal(points.sum(axis=0),result[:2]):raise ValueError("Path score mismatch")
    return np.r_[points.ravel(),result[2:6]],rec.records

def observed_scripts(z,s):
    pts=z.groupby(["game_id","half"])[["home_points","away_points"]].sum().unstack("half")
    pts.columns=[f"{side.split('_')[0]}_h{half}" for side,half in pts.columns]
    x=s.merge(pts.reset_index(),on="game_id",validate="one_to_one")
    p=z.loc[z.kind.ne("opening")].merge(s[["game_id","home_team","away_team"]],on="game_id",validate="many_to_one")
    if not (p.start_team.eq(p.home_team)|p.start_team.eq(p.away_team)).all():raise ValueError("Invalid team orientation")
    for side in ("home","away"):
        a=p.loc[p.start_team.eq(p[side+"_team"])].groupby("game_id").agg(**{side+"_snaps":("snaps","sum"),side+"_starts":("kind","size")}).reset_index()
        x=x.merge(a,on="game_id",how="left",validate="one_to_one")
    if x[VECTOR].isna().any().any():raise ValueError("Missing observed script components")
    return x

def score_vector(a):
    return np.column_stack([a[:,0]+a[:,2],a[:,1]+a[:,3]])

def script_metrics(a,w,y):
    v=a/SCALE;u=y/SCALE
    dist=np.linalg.norm(v[:,None,:]-v[None,:,:],axis=-1)
    m=w@a;row={"joint_energy":float(w@np.linalg.norm(v-u,axis=1)-.5*(w@dist@w))}
    # Marginal empirical CRPS and mean error for game script quantities.
    series={
        "half_margin":(a[:,0]-a[:,1],y[0]-y[1]),
        "half_total":(a[:,0]+a[:,1],y[0]+y[1]),
        "second_total":(a[:,2]+a[:,3],y[2]+y[3]),
        "home_snaps":(a[:,4],y[4]),"away_snaps":(a[:,5],y[5]),
        "home_starts":(a[:,6],y[6]),"away_starts":(a[:,7],y[7]),
        "total_snaps":(a[:,4]+a[:,5],y[4]+y[5])}
    for name,(d,t) in series.items():
        row[name+"_mae"]=float(abs(w@d-t))
        row[name+"_crps"]=float(w@abs(d-t)-.5*(w@abs(d[:,None]-d[None,:])@w))
        row[name+"_bias"]=float(w@d-t)
    def events(z):
        h=z[...,0]-z[...,1];f=h+z[...,2]-z[...,3]
        return np.stack([(h<0)&(f>0),(h>0)&(f<0),abs(h)>=14,
            z[...,0]+z[...,1]>=28,z[...,4]+z[...,5]>=130],axis=-1)
    pred=w@events(a);actual=events(y)
    row["compound_brier"]=float(np.square(pred-actual).mean())
    for i,(p,t) in enumerate(zip(pred,actual)):
        row[f"event_{i}_prob"]=float(p);row[f"event_{i}_actual"]=float(t)
    return row

def evaluate(intervals,openings,actual,archived,anchors):
    rows=[];paths=[];events=[]
    archived=archived.loc[archived.variant.eq("recent_score_tilt")]
    if archived.duplicated(["game_id","draw"]).any():raise ValueError("Duplicate archived draws")
    for (year,week),g in actual.loc[actual.season.ge(2025)].groupby(["season","week"]):
        cut=g.gameday.min();tr=prior(intervals,year,week,cut);op=prior(openings,year,week,cut)
        recent=tr.loc[tr.season.ge(year-1)]
        op_recent=op.loc[op.season.ge(year-1)]
        if len(op_recent)>=100:op=op_recent
        opening=np.stack([op[[f"{k}_{half}" for k in OPEN]].to_numpy(float) for half in (1,2)],axis=1)
        broad=Sampler(tr);rec=Sampler(recent);profiles=scoring_profiles(recent)
        h=prior(actual,year,week,cut);h=h.loc[h.season.ge(year-1)]
        if len(h)<100:raise ValueError("Insufficient historical script baseline")
        hist=h[VECTOR].to_numpy(float)
        for r in g.itertuples(index=False):
            old=archived.loc[archived.game_id.eq(r.game_id)].sort_values("draw")
            n=len(old)
            if n!=64 or not np.array_equal(old.draw.to_numpy(),np.arange(n)):raise ValueError("Missing archived draws")
            seed=426+int(year)*100000+int(week)*1000+sum(ord(c)*(i+1) for i,c in enumerate(r.game_id))
            rng=np.random.default_rng(seed);ix=rng.integers(len(opening),size=n)
            sampler=AdaptedSampler(broad,rec,matchup_theta(profiles,r.home_team,r.away_team))
            rng=np.random.default_rng(seed+1)
            results=[record_path(sampler,opening[i],r.home_team,r.away_team,rng) for i in ix]
            a=np.stack([v for v,_ in results]);score=score_vector(a)
            if not np.array_equal(score,old[["home","away"]].to_numpy(float)):
                raise ValueError("Archived score replay mismatch: "+r.game_id)
            p=anchors.loc[anchors.game_id.eq(r.game_id)&anchors.variant.eq("efficiency_anchor")]
            if len(p)!=1:raise ValueError("Missing unique anchor")
            target=p[["pred_home","pred_away"]].to_numpy(float)[0]
            w=anchor_weights(score,target)
            base=hist[np.random.default_rng(seed+2).integers(len(hist),size=n)]
            y=np.array([getattr(r,k) for k in VECTOR],float)
            for name,d,prob in (("historical_script",base,np.full(n,1/n)),("simulated_script",a,np.full(n,1/n)),("hybrid_script",a,w)):
                rows.append({"season":int(year),"week":int(week),"game_id":r.game_id,"variant":name,**script_metrics(d,prob,y)})
            v=pd.DataFrame(a,columns=VECTOR);v["game_id"]=r.game_id;v["season"]=year;v["draw"]=np.arange(n);v["hybrid_weight"]=w
            for hidx in (0,1):
                for kidx,key in enumerate(OPEN):v[f"opening_{hidx+1}_{key}"]=opening[ix,hidx,kidx]
            paths.append(v)
            # Store all interval events, not merely a terminal score.
            for j,(_,trace) in enumerate(results):
                for k,t in enumerate(trace):
                    events.append((r.game_id,year,j,k,*t))
        print("SCRIPT_WEEK",year,week,len(g),flush=True)
    return pd.DataFrame(rows),pd.concat(paths,ignore_index=True),pd.DataFrame(events,columns=["game_id","season","draw","sequence","half","offense","clock","field","lead","points_for","points_against","elapsed","terminal","next_field","same_offense","snaps"])

def summary(x):
    rng=np.random.default_rng(42);out=[]
    for year,g in x.groupby("season"):
        b=g.loc[g.variant.eq("simulated_script")].set_index("game_id")
        for name,v in g.groupby("variant"):
            v=v.set_index("game_id")
            if set(v.index)!=set(b.index):raise ValueError("Unmatched scripts")
            row={"season":int(year),"variant":name,"games":len(v)}
            for k in v.select_dtypes(include="number").columns:
                if k not in ("season","week"):row[k]=float(v[k].mean())
            for k in ("joint_energy","compound_brier","half_margin_crps","half_total_crps","total_snaps_crps"):
                d=(v[k]-b.reindex(v.index)[k]).to_numpy()
                ix=rng.integers(len(d),size=(1000,len(d)))
                row[k+"_delta_vs_sim_95"]=np.quantile(d[ix].mean(axis=1),[.025,.975]).tolist()
            out.append(row)
    return out

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--end",type=int,required=True);ap.add_argument("--output",default="reports/hybrid_script");a=ap.parse_args()
    configure_cache(Path(".nfl_cache"));out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    fs=[];opens=[];truth=[]
    for year in range(2020,a.end+1):
        s=normalize_schedule(load_nflverse_schedules([year]).to_pandas())
        s=s.loc[s.game_type.eq("REG")&s.home_score.notna()&s.away_score.notna(),["game_id","season","week","gameday","home_team","away_team"]].copy();s["gameday"]=pd.to_datetime(s.gameday)
        z=pd.read_parquet(f"reports/half_boundary/half_intervals_{year}.parquet")
        fs.append(prepare(z,s));opens.append(opening_pairs(z,s));truth.append(observed_scripts(z,s))
    x,paths,events=evaluate(pd.concat(fs,ignore_index=True),pd.concat(opens,ignore_index=True),pd.concat(truth,ignore_index=True),
        pd.read_parquet("reports/regulation_adaptation/score_draws.parquet"),pd.read_parquet("reports/hybrid_anchor/anchor_predictions.parquet"))
    r=summary(x);x.to_parquet(out/"game_metrics.parquet",index=False);paths.to_parquet(out/"path_summaries.parquet",index=False);events.to_parquet(out/"interval_events.parquet",index=False);pd.DataFrame(r).to_csv(out/"comparisons.csv",index=False)
    (out/"report.json").write_text(json.dumps({"results":r,"paths":len(paths),"events":len(events),"limitations":["Replay must match every saved score pair exactly; scores alone cannot prove historical path identity. Opening scores included in summary; interval events exclude opening rows.","Candidate intervals, not official possessions. Approximate rule feasibility, regulation only. Reweighted entire paths, no modified score or volume. 64 draws; fixed scale choices and finite support.","Historical script baseline uses prior/current-season league game vectors, no team identity; compare primarily paired raw versus hybrid paths. No player simulation, overtime or market evaluation.","Retrospective 2025–26 research already examined repeatedly; game bootstrap does not address serial dependence/model selection. No production promotion."]},indent=2)+"\n")
    print("HYBRID_SCRIPT_RESULTS",json.dumps(r),flush=True)
if __name__=="__main__":main()
