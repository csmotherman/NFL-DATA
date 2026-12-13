"""Regulation prototype ablation: recency and scoring propensity.

Retain whole historical interval tuples and original clock bounds. Compare
recent-context sampling with a bounded pregame offense/defense scoring tilt.
Weights fixed exploratory choices, NOT optimized/calibrated probabilities.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from regulation_prototype import Sampler,simulate,opening_pairs,prior,OPEN
from matchup_joint_research import prepare
from regulation_diagnostics import metrics
from nfl_edge import configure_cache,normalize_schedule
from schedule_loader import load_nflverse_schedules

def scoring_profiles(x):
    # Points for the original offense's team include all scoring during the
    # candidate interval. This is not causal offensive talent.
    league=float(x.points_for.mean())
    if not np.isfinite(league) or league<=0:raise ValueError("Invalid league rate")
    def profile(side):
        r={}
        for name,g in x.groupby(side):
            games=g[["game_id","gameday"]].drop_duplicates().sort_values(["gameday","game_id"]).tail(8)
            a=g.loc[g.game_id.isin(games.game_id)]
            r[name]=(float(a.points_for.sum())+60*league)/(len(a)+60)
        return r
    venue=x.start_team.eq(x.home_team)
    # Fixed shrinkage of home/away scoring effect towards the league mean.
    h=x.loc[venue,"points_for"];a=x.loc[~venue,"points_for"]
    home=(h.sum()+200*league)/(len(h)+200)
    away=(a.sum()+200*league)/(len(a)+200)
    return league,profile("start_team"),profile("opponent_team"),float(home/league),float(away/league)

def matchup_theta(profiles,home,away):
    league,off,de,hr,ar=profiles
    def theta(t,o,venue):
        rate=(off.get(t,league)+de.get(o,league))/2
        return float(np.clip(np.log(max(rate*venue/league,.1)),-.5,.5))
    return {home:theta(home,away,hr),away:theta(away,home,ar)}

class AdaptedSampler:
    def __init__(self,broad,recent,theta=None):
        self.broad=broad;self.recent=recent;self.theta=theta or {}
        self.max_points=max(float(broad.v[:,0].max()),float(recent.v[:,0].max()))
        self.attempts=0;self.accepted=0
    def draw(self,clock,field,lead,half,off,de,units,rng):
        theta=self.theta.get(off,0.)
        # Rejection sampling implements exponential reweighting of the whole
        # proposal distribution. It never edits scoring or field/clock values.
        bound=max(0.,theta*self.max_points/7.)
        for _ in range(1000):
            sampler=self.recent if rng.random()<.75 else self.broad
            d,f=sampler.draw(clock,field,lead,half,off,de,False,rng)
            self.attempts+=1
            if theta==0 or rng.random()<np.exp(theta*d[0]/7.-bound):
                self.accepted+=1
                return d,f
        raise RuntimeError("Tilt rejection limit exceeded")

def evaluate(intervals,openings,truth,previous,draws):
    rows=[];saved=[]
    for (year,week),g in truth.loc[truth.season.ge(2025)].groupby(["season","week"]):
        cut=g.gameday.min();tr=prior(intervals,year,week,cut);op=prior(openings,year,week,cut)
        recent=tr.loc[tr.season.ge(year-1)]
        if len(tr)<1000 or len(recent)<1000 or len(op)<100:raise ValueError("Insufficient prior evidence")
        op_recent=op.loc[op.season.ge(year-1)]
        if len(op_recent)>=100:op=op_recent
        opening=np.stack([op[[f"{k}_{half}" for k in OPEN]].to_numpy(float) for half in (1,2)],axis=1)
        broad_sampler=Sampler(tr);recent_sampler=Sampler(recent);profiles=scoring_profiles(recent)
        for r in g.itertuples(index=False):
            # Common opening pairs; separate deterministic random streams.
            seed=426+int(year)*100000+int(week)*1000+sum(ord(c)*(i+1) for i,c in enumerate(r.game_id))
            rng=np.random.default_rng(seed);ix=rng.integers(len(opening),size=draws)
            old=previous.loc[previous.game_id.eq(r.game_id)]
            if set(old.variant)!={"score_baseline","context","context_units"}:raise ValueError("Missing original forecasts")
            actual_margin=float(r.home_points-r.away_points);actual_total=float(r.home_points+r.away_points)
            variants={k:(v[["home","away"]].to_numpy(float),None,None) for k,v in old.groupby("variant")}
            theta=matchup_theta(profiles,r.home_team,r.away_team)
            for name,tilt in (("recent_context",{}),("recent_score_tilt",theta)):
                sampler=AdaptedSampler(broad_sampler,recent_sampler,tilt)
                rng=np.random.default_rng(seed+1)
                d=np.stack([simulate(sampler,opening[i],r.home_team,r.away_team,False,rng) for i in ix])
                variants[name]=(d[:,:2],d,sampler.accepted/sampler.attempts)
                saved.append(pd.DataFrame({"season":year,"game_id":r.game_id,"variant":name,"draw":np.arange(draws),"home":d[:,0],"away":d[:,1]}))
            for name,(a,d,acc) in variants.items():
                z={"season":int(year),"week":int(week),"game_id":r.game_id,"variant":name,
                   **metrics(a,np.full(len(a),1/len(a)),actual_margin,actual_total),
                   "pred_total":float(a.sum(axis=1).mean()),"actual_total":actual_total,
                   "pred_starts":float(d[:,4:6].sum(axis=1).mean()) if d is not None else np.nan,
                   "pred_snaps":float(d[:,2:4].sum(axis=1).mean()) if d is not None else np.nan,
                   "actual_starts":float(r.actual_starts),"actual_snaps":float(r.actual_snaps),
                   "acceptance":acc if acc is not None else np.nan,
                   "theta_home":theta[r.home_team] if name=="recent_score_tilt" else np.nan,
                   "theta_away":theta[r.away_team] if name=="recent_score_tilt" else np.nan}
                rows.append(z)
        print("ADAPT_WEEK",year,week,len(g),flush=True)
    return pd.DataFrame(rows),pd.concat(saved,ignore_index=True)

def summarize(x):
    rng=np.random.default_rng(42);rows=[]
    for year,g in x.groupby("season"):
        for name,v in g.groupby("variant"):
            v=v.set_index("game_id")
            row={"season":int(year),"variant":name,"games":len(v)}
            for metric in ("margin_abs","total_abs","margin_crps","total_crps","result_brier","margin_bias","total_bias","total_sd","total_80","pred_total","actual_total","pred_starts","actual_starts","pred_snaps","actual_snaps","acceptance"):
                row[metric]=float(v[metric].mean()) if v[metric].notna().any() else None
            for baseline in ("context","score_baseline","recent_context"):
                b=g.loc[g.variant.eq(baseline)].set_index("game_id")
                if set(v.index)!=set(b.index):raise ValueError("Unmatched games")
                for metric in ("margin_crps","total_crps"):
                    d=(v[metric]-b.reindex(v.index)[metric]).to_numpy()
                    ix=rng.integers(0,len(d),size=(1000,len(d)))
                    row[f"{metric}_vs_{baseline}_95"]=[float(t) for t in np.quantile(d[ix].mean(axis=1),[.025,.975])]
            rows.append(row)
    return rows

def main():
    p=argparse.ArgumentParser();p.add_argument("--end",type=int,required=True);p.add_argument("--draws",type=int,default=64);p.add_argument("--input",default="reports/half_boundary");p.add_argument("--previous",default="reports/regulation_prototype/score_draws.parquet");p.add_argument("--output-dir",default="reports/regulation_adaptation");a=p.parse_args()
    configure_cache(Path(".nfl_cache"));out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True)
    intervals=[];opens=[];actual=[]
    for year in range(2020,a.end+1):
        s=normalize_schedule(load_nflverse_schedules([year]).to_pandas())
        s=s.loc[s.game_type.eq("REG")&s.home_score.notna()&s.away_score.notna()].copy();s["gameday"]=pd.to_datetime(s.gameday)
        z=pd.read_parquet(Path(a.input)/f"half_intervals_{year}.parquet")
        intervals.append(prepare(z,s));opens.append(opening_pairs(z,s))
        total=z.groupby("game_id")[["home_points","away_points"]].sum().reset_index()
        v=z.loc[z.kind.ne("opening")].groupby("game_id").agg(actual_starts=("kind","size"),actual_snaps=("snaps","sum")).reset_index()
        actual.append(s[["game_id","season","week","gameday","home_team","away_team"]].merge(total,on="game_id",validate="one_to_one").merge(v,on="game_id",validate="one_to_one"))
    x,d=evaluate(pd.concat(intervals,ignore_index=True),pd.concat(opens,ignore_index=True),pd.concat(actual,ignore_index=True),pd.read_parquet(a.previous),a.draws)
    r=summarize(x);x.to_parquet(out/"game_metrics.parquet",index=False);d.to_parquet(out/"score_draws.parquet",index=False);pd.DataFrame(r).to_csv(out/"comparisons.csv",index=False)
    (out/"report.json").write_text(json.dumps({"results":r,"limitations":["Fixed 75% recent current/prior-season proposal and 25% broad prior history; prior date/week cutoffs. Earlier eight team-games and 60 opportunity shrinkage for scoring propensity, venue shrinkage 200, bounded theta. No learned calibration.","Scoring propensity is team scoring within candidate intervals, including non-offense events; not causal or opponent-adjusted ability. Full joint tuples retained but NFL rule feasibility not guaranteed.","New variants share opening pairs but original stored draws use different random streams; paired game comparisons include Monte Carlo noise. 64 draws, retrospective 2025–26; no independent confirmation.","Regulation only, no overtime, market, personnel or production promotion."]},indent=2)+"\n")
    print("ADAPTATION_RESULTS",json.dumps(r),flush=True)
if __name__=="__main__":main()
