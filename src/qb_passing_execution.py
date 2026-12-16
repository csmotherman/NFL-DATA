"""Test QB workload and QB-conditioned target execution independently.

Frozen team and receiver opportunities. Compare identical random streams,
with prior-only quarterback catch/yard donors in a separate experimental arm.
Target completions and primary receiving yards reconcile to QB totals.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import nflreadpy as nfl
from football_facts import CORE
from script_player_execution import outcomes,tail_games,matrix,actual_matrix,TARGET,QB
from script_player_allocation import OTHER,UNKNOWN,crps
from regulation_prototype import prior
from nfl_edge import configure_cache,normalize_schedule
from schedule_loader import load_nflverse_schedules

METRICS={QB:("target_completions","target_passing_yards"),TARGET:("receptions","receiving_yards")}

class PassingPools:
    def __init__(self,h):
        h=h.loc[np.isfinite(h.catch)&np.isfinite(h.yards)]
        if h.empty:raise ValueError("Missing target outcomes")
        def pools(side,window):
            return {k:tail_games(v,window)[["catch","yards"]].to_numpy(float) for k,v in h.groupby(side)}
        self.league=h[["catch","yards"]].to_numpy(float)
        self.off=pools("team",8);self.de=pools("opponent_team",8)
        self.receiver=pools("actor_id",16);self.qb=pools("qb_id",16)
    def sample(self,team,opp,receiver,qb_ids,u,conditional):
        # The same uniform variates are consumed in every arm. QB donor
        # selection replaces a bounded fraction of base draws, not workload.
        n=len(qb_ids)
        if not n:return np.zeros((0,2))
        r=self.receiver.get(receiver,np.zeros((0,2)))
        rs=.5*len(r)/(len(r)+50)
        pools=(self.off.get(team,self.league),self.de.get(opp,self.league),r)
        choice=np.where(u[:,0]<(1-rs)/2,0,np.where(u[:,0]<1-rs,1,2))
        out=np.empty((n,2))
        for i,p in enumerate(pools):
            m=choice==i
            if m.any():out[m]=p[np.minimum((u[m,1]*len(p)).astype(int),len(p)-1)]
        if conditional:
            for q in np.unique(qb_ids):
                p=self.qb.get(q,np.zeros((0,2)))
                strength=.30*len(p)/(len(p)+100) if q not in (OTHER,UNKNOWN) else 0.
                m=(qb_ids==q)&(u[:,2]<strength)
                if m.any():out[m]=p[np.minimum((u[m,3]*len(p)).astype(int),len(p)-1)]
        return out

def simulate(qcounts,tcounts,qids,tids,pool,team,opp,seed,conditional):
    if (qcounts<0).any() or (tcounts<0).any() or (tcounts.sum(axis=1)>qcounts.sum(axis=1)).any():raise ValueError("Invalid target capacity")
    n=len(qcounts);q=np.zeros((n,len(qids),2));t=np.zeros((n,len(tids),2))
    # Separate per-path slot and execution RNG streams; receiver outcomes are
    # identical in the two nonconditional arms even when QB identities change.
    for i in range(n):
        slot_rng=np.random.default_rng(np.random.SeedSequence([seed,i,0]))
        exec_rng=np.random.default_rng(np.random.SeedSequence([seed,i,1]))
        slots=np.repeat(np.arange(len(qids)),qcounts[i]);slot_rng.shuffle(slots)
        cursor=0
        for j,actor in enumerate(tids):
            k=int(tcounts[i,j]);idx=slots[cursor:cursor+k];cursor+=k
            d=pool.sample(team,opp,actor,np.asarray(qids)[idx],exec_rng.random((k,4)),conditional)
            t[i,j]=d.sum(axis=0);np.add.at(q[i],idx,d)
    if not np.allclose(q.sum(axis=1),t.sum(axis=1)):raise ValueError("Passing mass not conserved")
    if (q[:,:,0]>qcounts).any() or (t[:,:,0]>tcounts).any():raise ValueError("Invalid completions")
    return {QB:q,TARGET:t}

def evaluate(frame,schedule,player,family,qb,chart,tiers):
    player=player.loc[player.variant.eq("shared_game")]
    family=family.loc[family.variant.eq("context_units")]
    qb=qb.loc[qb.variant.eq("rank_scenarios")]
    chart=chart.loc[chart.hours_before_kickoff.eq(1)&chart.status.eq("ok")&chart.top_qb.notna()]
    if chart.duplicated(["game_id","team"]).any():raise ValueError("Duplicate charts")
    chart=chart.set_index(["game_id","team"])
    tiers=tiers.loc[tiers.variant.eq("shared_game")&tiers.population.eq(TARGET)].set_index(["game_id","team","actor_id"]).tier
    schedule=schedule.copy();schedule["gameday"]=pd.to_datetime(schedule.gameday)
    rows=[];saved=[];audits=[]
    for (year,week),games in schedule.loc[schedule.game_id.isin(player.game_id)].groupby(["season","week"]):
        history=prior(frame,year,week,games.gameday.min());pool=PassingPools(history)
        pg=player.loc[player.game_id.isin(games.game_id)];qg=qb.loc[qb.game_id.isin(games.game_id)]
        for r in games.itertuples(index=False):
            f=family.loc[family.game_id.eq(r.game_id)].sort_values("draw")
            w=f.weight.to_numpy(float)
            if len(w)!=64 or not np.isclose(w.sum(),1) or (w<0).any():raise ValueError("Invalid path weights")
            for side,team,opp in (("home",r.home_team,r.away_team),("away",r.away_team,r.home_team)):
                g=pg.loc[pg.game_id.eq(r.game_id)&pg.team.eq(team)]
                a=qg.loc[qg.game_id.eq(r.game_id)&qg.team.eq(team)]
                if g.empty or a.empty:raise ValueError("Missing archived paths")
                qi,old=matrix(g,QB);ni,new=matrix(a,QB);ti,targets=matrix(g,TARGET)
                ids=sorted(set(qi)|set(ni))
                old=pd.DataFrame(old,columns=qi).reindex(columns=ids,fill_value=0).to_numpy(int)
                new=pd.DataFrame(new,columns=ni).reindex(columns=ids,fill_value=0).to_numpy(int)
                if not np.array_equal(old.sum(axis=1),new.sum(axis=1)) or not np.array_equal(new.sum(axis=1),f[side+"_db"].to_numpy(int)):raise ValueError("QB path mass mismatch")
                t=frame.loc[frame.game_id.eq(r.game_id)&frame.team.eq(team)]
                if not np.isfinite(t[["catch","yards"]].to_numpy(float)).all():raise ValueError("Unknown actual target outcome")
                ck=(r.game_id,team);covered=ck in chart.index
                top=str(chart.loc[ck,"top_qb"]) if covered else None
                changed=bool(chart.loc[ck,"changed"]==True) if covered else False
                seed=42+sum((i+1)*ord(c) for i,c in enumerate(r.game_id+team))
                variants={}
                for name,counts,conditional in (("historical_qb",old,False),("depth_qb",new,False),("depth_qb_execution",new,True)):
                    variants[name]=simulate(counts,targets,ids,ti,pool,team,opp,seed,conditional)
                if not np.array_equal(variants["historical_qb"][TARGET],variants["depth_qb"][TARGET]):raise ValueError("Workload-only comparison changed receiver outcomes")
                for role,support in ((QB,ids),(TARGET,ti)):
                    y=actual_matrix(t,t,role,support)
                    for name,d in variants.items():
                        for j,actor in enumerate(support):
                            tier="top_chart" if role==QB and actor==top else "other_qb" if role==QB else tiers.loc[(r.game_id,team,actor)]
                            for k,metric in enumerate(METRICS[role]):
                                v=d[role][:,j,k];actual=float(y[j,k]);mean=float(w@v)
                                rows.append(dict(season=int(year),game_id=r.game_id,team=team,actor_id=actor,metric=metric,tier=tier,covered=covered,changed=changed,variant=name,actual=actual,pred=mean,mae=abs(mean-actual),crps=crps(v,w,actual)))
                        # Team totals on each path, distinct from individual
                        # projections; both roles reconcile to the same totals.
                        if role==QB:
                            for k,metric in enumerate(METRICS[role]):
                                v=d[role][:,:,k].sum(axis=1);actual=float(y[:,k].sum());mean=float(w@v)
                                rows.append(dict(season=int(year),game_id=r.game_id,team=team,actor_id="__TEAM_TOTAL__",metric=metric,tier="team_total",covered=covered,changed=changed,variant=name,actual=actual,pred=mean,mae=abs(mean-actual),crps=crps(v,w,actual)))
                        if name=="depth_qb_execution":
                            for k,metric in enumerate(METRICS[role]):
                                v=pd.DataFrame(d[role][:,:,k],columns=support);v["draw"]=np.arange(len(w));v=v.melt(id_vars="draw",var_name="actor_id",value_name="value")
                                v["game_id"]=r.game_id;v["team"]=team;v["metric"]=metric;saved.append(v)
                audits.append(dict(game_id=r.game_id,team=team,covered=covered,changed=changed,top_chart=top))
        print("QB_PASSING_WEEK",year,week,len(games),flush=True)
    return pd.DataFrame(rows),pd.concat(saved,ignore_index=True),audits

def summarize(x):
    rng=np.random.default_rng(42);rows=[]
    for (year,metric,tier),g in x.groupby(["season","metric","tier"]):
        for label,v in (("all",g),("changed",g.loc[g.changed])):
            if v.empty:continue
            p=v.pivot(index=["game_id","team","actor_id"],columns="variant",values=["mae","crps"])
            if p.isna().any().any():raise ValueError("Unmatched player outcomes")
            for loss in ("mae","crps"):
                for base,variant in (("historical_qb","depth_qb"),("depth_qb","depth_qb_execution")):
                    d=(p[loss][variant]-p[loss][base]).groupby(level="game_id").agg(["sum","count"])
                    ix=rng.integers(len(d),size=(1000,len(d)))
                    boot=d["sum"].to_numpy()[ix].sum(axis=1)/d["count"].to_numpy()[ix].sum(axis=1)
                    rows.append(dict(season=int(year),metric=metric,tier=tier,group=label,loss=loss,base=base,variant=variant,n=len(p),baseline=float(p[loss][base].mean()),error=float(p[loss][variant].mean()),delta_95=np.quantile(boot,[.025,.975]).tolist()))
    return rows

def main():
    p=argparse.ArgumentParser();p.add_argument("--end",type=int,required=True);a=p.parse_args()
    configure_cache(Path(".nfl_cache"));out=Path("reports/qb_passing");out.mkdir(parents=True,exist_ok=True)
    fs=[];ss=[]
    for year in range(2020,a.end+1):
        s=normalize_schedule(load_nflverse_schedules([year]).to_pandas());s=s.loc[s.game_type.eq("REG")&s.home_score.notna()&s.away_score.notna()]
        raw=nfl.load_pbp([year]).select(list(dict.fromkeys(CORE+["qtr","receiving_yards"]))).to_pandas()
        fs.append(outcomes(raw,s)[TARGET]);ss.append(s)
    x,d,audit=evaluate(pd.concat(fs,ignore_index=True),pd.concat(ss,ignore_index=True),
        pd.read_parquet("reports/script_player/player_draws.parquet"),pd.read_parquet("reports/script_family_volume/family_draws.parquet"),
        pd.read_parquet("reports/qb_workload/qb_draws.parquet"),pd.read_parquet("reports/qb_availability/asof_candidates.parquet"),pd.read_parquet("reports/script_player/player_metrics.parquet"))
    r=summarize(x);x.to_parquet(out/"metrics.parquet",index=False);d.to_parquet(out/"passing_draws.parquet",index=False);pd.DataFrame(r).to_csv(out/"comparisons.csv",index=False)
    (out/"report.json").write_text(json.dumps({"results":r,"audit":audit,"limitations":["Same archived team/receiver opportunities; only QB identity allocation and then bounded QB target outcome donor mix change. Fresh random streams, not exact prior execution replay. Receiver totals identical under workload-only comparison.","QB-specific target donors capture observed historical outcomes, not isolated QB ability or chemistry. No modeled sacks, scrambles, untargeted passing attempts, official passing totals or touchdown reconciliation.","Depth charts timestamp-qualified not confirmed lineups; injury status incomplete. Changed group is retrospective. Fixed mix and 64 paths; repeated retrospective folds; no prospective confirmation or deployment."]},indent=2)+"\n")
    print("QB_PASSING_RESULTS",json.dumps([v for v in r if v["tier"] in ("top_chart","team_total","high") and v["group"]=="all"]),flush=True)
if __name__=="__main__":main()
