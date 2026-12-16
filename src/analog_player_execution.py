"""Similarity-weighted execution with identical saved player opportunities.

Compare common-random-number uniform vs matchup-weighted execution donors.
Use prior-only snapshots of the historical matchup, not its realized outcomes,
for similarity. Actual donor catch/yard pairs are sampled jointly. QB and
receiver totals reconcile through the existing simulator.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import nflreadpy as nfl
from football_facts import CORE
from nfl_edge import configure_cache,normalize_schedule
from schedule_loader import load_nflverse_schedules
from regulation_prototype import prior
from matchup_analog_research import features,OFF,DEF,PACE
from script_player_execution import outcomes,tail_games,simulate,METRICS,TARGET,RUN
from script_player_allocation import crps

def donor_weights(donors,current,cols,scale):
    a=donors[cols].to_numpy(float);b=current[cols].to_numpy(float)
    valid=np.isfinite(a)&np.isfinite(b)&np.isfinite(scale)&(scale>1e-8)
    z=np.divide(a-b,scale,out=np.zeros_like(a),where=valid)
    n=valid.sum(axis=1)
    distance=np.divide((z*z).sum(axis=1),n,out=np.full(len(a),np.inf),where=n>=max(2,len(cols)//2))
    # Narrower kernel than the previous residual experiment, but preserve
    # at least half the original play-weighted donor distribution.
    w=np.exp(-distance)
    if not w.sum()>0:return np.full(len(a),1/len(a))
    return .5/len(a)+.5*w/w.sum()

class Pools:
    def __init__(self,h,context):
        h=h.loc[np.isfinite(h.yards)&np.isfinite(h.catch)].copy()
        if h.empty:raise ValueError("Empty donor pool")
        self.league=h[["catch","yards"]].to_numpy(float)
        # Merge only historical, prior-week feature snapshots for donor rows.
        h=h.merge(context.drop(columns=["season","week","gameday","opponent_team"]),on=["game_id","team"],how="left",validate="many_to_one")
        self.off={k:tail_games(v,8) for k,v in h.groupby("team")}
        self.de={k:tail_games(v,8) for k,v in h.groupby("opponent_team")}
        self.players={k:tail_games(v,16)[["catch","yards"]].to_numpy(float) for k,v in h.groupby("actor_id")}
        self.scale={tuple(cols):context[cols].std().to_numpy(float) for cols in (DEF+PACE,OFF)}
    def matchup(self,team,opp,current,analog):
        return Match(self,team,opp,current,analog)

class Match:
    def __init__(self,pools,team,opp,current,analog):
        self.p=pools;self.tables=[];self.cdf=[]
        for h,cols in ((pools.off.get(team),DEF+PACE),(pools.de.get(opp),OFF)):
            if h is None or h.empty:
                a=pools.league;w=np.full(len(a),1/len(a))
            else:
                a=h[["catch","yards"]].to_numpy(float)
                w=donor_weights(h,current,cols,pools.scale[tuple(cols)]) if analog else np.full(len(a),1/len(a))
            self.tables.append(a);self.cdf.append(np.cumsum(w))
    def sample(self,team,opp,actor,n,rng,personal):
        if n==0:return np.zeros((0,2))
        p=self.p.players.get(actor,np.zeros((0,2)))
        strength=.5*len(p)/(len(p)+50) if personal else 0.
        # Fixed number of random variates in both arms, so changing donor
        # weights does not change other opportunity or pairing randomness.
        choice=rng.random(n);u=rng.random(n)
        idx=np.where(choice<(1-strength)/2,0,np.where(choice<1-strength,1,2))
        result=np.empty((n,2))
        for i,(a,cdf) in enumerate(zip(self.tables,self.cdf)):
            m=idx==i
            result[m]=a[np.minimum(np.searchsorted(cdf,u[m]),len(a)-1)]
        m=idx==2
        if m.any():result[m]=p[np.minimum((u[m]*len(p)).astype(int),len(p)-1)]
        return result

def evaluate(frames,schedule,ctx,player,family,actual):
    player=player.loc[player.variant.eq("shared_game")]
    family=family.loc[family.variant.eq("context_units")]
    actual=actual.loc[actual.variant.eq("script_player")].copy()
    keys=["game_id","team","actor_id","metric"]
    if actual.duplicated(keys).any():raise ValueError("Duplicate historical truth")
    actual=actual.set_index(keys)
    rows=[];saved=[]
    for (year,week),games in schedule.loc[schedule.game_id.isin(player.game_id)].groupby(["season","week"]):
        cut=games.gameday.min();h=prior(ctx,year,week,cut)
        pools={k:Pools(prior(v,year,week,cut),h) for k,v in frames.items()}
        pg=player.loc[player.game_id.isin(games.game_id)]
        for r in games.itertuples(index=False):
            f=family.loc[family.game_id.eq(r.game_id)].sort_values("draw")
            w=f.weight.to_numpy(float)
            if len(w)!=64 or not np.isclose(w.sum(),1):raise ValueError("Missing family weights")
            for team,opp in ((r.home_team,r.away_team),(r.away_team,r.home_team)):
                g=pg.loc[pg.game_id.eq(r.game_id)&pg.team.eq(team)]
                if g.empty:continue
                cur=ctx.loc[ctx.game_id.eq(r.game_id)&ctx.team.eq(team)]
                if len(cur)!=1:raise ValueError("Missing unique matchup")
                seed=42+sum((i+1)*ord(c) for i,c in enumerate(r.game_id+team))
                for name in ("uniform","analog"):
                    model={k:v.matchup(team,opp,cur.iloc[0],name=="analog") for k,v in pools.items()}
                    ids,p=simulate(g,team,opp,model,np.random.default_rng(seed),True)
                    for role,metrics in METRICS.items():
                        for j,actor in enumerate(ids[role]):
                            for m,metric in enumerate(metrics):
                                k=(r.game_id,team,actor,metric)
                                if k not in actual.index:raise ValueError("Missing verified player outcome")
                                truth=actual.loc[k];d=p[role][:,j,m]
                                y=float(truth.actual);mean=float(w@d)
                                rows.append(dict(season=int(year),game_id=r.game_id,team=team,actor_id=actor,metric=metric,tier=truth.tier,variant=name,actual=y,pred=mean,mae=abs(mean-y),crps=crps(d,w,y)))
                        for m,metric in enumerate(metrics):
                            q=pd.DataFrame(p[role][:,:,m],columns=ids[role]);q["draw"]=np.arange(len(w))
                            q=q.melt(id_vars="draw",var_name="actor_id",value_name="value")
                            q["game_id"]=r.game_id;q["team"]=team;q["metric"]=metric;q["variant"]=name;saved.append(q)
        print("ANALOG_EXECUTION_WEEK",year,week,len(games),flush=True)
    return pd.DataFrame(rows),pd.concat(saved,ignore_index=True)

def summarize(x):
    rng=np.random.default_rng(42);rows=[]
    for (year,metric,tier),g in x.groupby(["season","metric","tier"]):
        p=g.pivot(index=["game_id","team","actor_id"],columns="variant",values=["mae","crps"])
        if p.isna().any().any():raise ValueError("Unmatched variants")
        for loss in ("mae","crps"):
            d=(p[loss].analog-p[loss].uniform).groupby(level="game_id").agg(["sum","count"])
            ix=rng.integers(len(d),size=(1000,len(d)))
            boot=d["sum"].to_numpy()[ix].sum(axis=1)/d["count"].to_numpy()[ix].sum(axis=1)
            rows.append(dict(season=int(year),metric=metric,tier=tier,loss=loss,player_games=len(p),uniform=float(p[loss].uniform.mean()),analog=float(p[loss].analog.mean()),delta_95=np.quantile(boot,[.025,.975]).tolist()))
    return rows

def main():
    p=argparse.ArgumentParser();p.add_argument("--end",type=int,required=True);a=p.parse_args()
    configure_cache(Path(".nfl_cache"));out=Path("reports/analog_execution");out.mkdir(parents=True,exist_ok=True)
    fs={TARGET:[],RUN:[]};ss=[]
    for y in range(2020,a.end+1):
        s=normalize_schedule(load_nflverse_schedules([y]).to_pandas());s=s.loc[s.game_type.eq("REG")&s.home_score.notna()&s.away_score.notna()].copy()
        s["gameday"]=pd.to_datetime(s.gameday);ss.append(s)
        raw=nfl.load_pbp([y]).select(list(dict.fromkeys(CORE+["qtr","receiving_yards"]))).to_pandas()
        for k,v in outcomes(raw,s).items():fs[k].append(v)
    ctx=features(pd.read_parquet("reports/football_context/context_panel.parquet"))
    x,d=evaluate({k:pd.concat(v,ignore_index=True) for k,v in fs.items()},pd.concat(ss,ignore_index=True),ctx,pd.read_parquet("reports/script_player/player_draws.parquet"),pd.read_parquet("reports/script_family_volume/family_draws.parquet"),pd.read_parquet("reports/script_execution/player_metrics.parquet"))
    r=summarize(x);x.to_parquet(out/"player_metrics.parquet",index=False);d.to_parquet(out/"draws.parquet",index=False);pd.DataFrame(r).to_csv(out/"comparisons.csv",index=False)
    (out/"report.json").write_text(json.dumps({"results":r,"limitations":["Matched common-random-number uniform and analog donor arms on the same archived player opportunities. Uniform arm is a fresh Monte Carlo draw, not exact prior execution replay.","Similarity uses prior eight-game raw matchup profiles; opponent-adjusted causality not established. Only offense/defense donor weights change, individual donor pool unchanged. Fixed 50% uniform floor and kernel, missing profiles default to uniform.","Analytical identified-target passing and designed rushing yards, not official stats. No active roster, scoring reconciliation, touchdowns, or untouched prospective validation. No production promotion."]},indent=2)+"\n")
    print("ANALOG_EXECUTION_HIGH",json.dumps([v for v in r if v["tier"]=="high"]),flush=True)
if __name__=="__main__":main()
