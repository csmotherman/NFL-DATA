"""Joint player execution on archived regulation opportunity draws.

Identified-target completions and primary receiver yards are jointly sampled.
Assign each target to a simulated QB dropback slot without replacement, so
QB identified-target completions/yardage equal receiver totals on every path.
Designed rushing play yards are sampled separately. Not official box scores.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import nflreadpy as nfl
from football_facts import CORE
from football_roles import assign_qb
from data_join_audit import play_masks
from data_contract import normalize_teams
from regulation_prototype import prior
from script_player_allocation import OTHER,UNKNOWN,crps
from nfl_edge import configure_cache,normalize_schedule
from schedule_loader import load_nflverse_schedules

TARGET="identified_targets";RUN="designed_rushes";QB="dropbacks"
METRICS={TARGET:("receptions","receiving_yards"),RUN:("rushing_yards",),QB:("target_completions","target_passing_yards")}

def outcomes(raw,s):
    p=raw.loc[raw.season_type.eq("REG")&raw.game_id.isin(s.game_id)&raw.qtr.between(1,4)].copy()
    if p.duplicated(["game_id","play_id"]).any():raise ValueError("Duplicate source play")
    p=normalize_teams(p.rename(columns={"posteam":"team","defteam":"opponent_team"}))
    m=play_masks(p);qb,_=assign_qb(p)
    p["qb_id"]=qb.fillna(UNKNOWN)
    t=p.loc[m["target"].fillna(False)].copy()
    t["actor_id"]=t.receiver_player_id.astype("string").fillna(UNKNOWN)
    t["catch"]=pd.to_numeric(t.complete_pass,errors="coerce").where(t.complete_pass.isin([0,1]))
    t["yards"]=pd.to_numeric(t.receiving_yards,errors="coerce").where(t.catch.eq(1),0).where(t.catch.notna())
    u=p.loc[m["designed_rush"].fillna(False)].copy()
    u["actor_id"]=u.rusher_player_id.astype("string").fillna(UNKNOWN)
    u["yards"]=pd.to_numeric(u.yards_gained,errors="coerce");u["catch"]=0.
    for frame in (t,u):
        for key in ("catch","yards"):frame[key]=pd.to_numeric(frame[key],errors="coerce").astype(float)
    cols=["game_id","season","week","team","opponent_team","actor_id","qb_id","catch","yards"]
    return {k:v[cols].merge(s[["game_id","gameday"]],on="game_id",validate="many_to_one").assign(gameday=lambda x:pd.to_datetime(x.gameday)) for k,v in ((TARGET,t),(RUN,u))}

def tail_games(x,n):
    ids=x[["game_id","gameday"]].drop_duplicates().sort_values(["gameday","game_id"]).tail(n).game_id
    return x.loc[x.game_id.isin(ids)]

class Execution:
    def __init__(self,h):
        h=h.loc[np.isfinite(h.yards)&np.isfinite(h.catch)].copy()
        if h.empty:raise ValueError("No observed execution")
        self.league=h[["catch","yards"]].to_numpy(float)
        self.off={k:tail_games(v,8)[["catch","yards"]].to_numpy(float) for k,v in h.groupby("team")}
        self.de={k:tail_games(v,8)[["catch","yards"]].to_numpy(float) for k,v in h.groupby("opponent_team")}
        self.players={k:tail_games(v,16)[["catch","yards"]].to_numpy(float) for k,v in h.groupby("actor_id")}
    def sample(self,team,opp,actor,n,rng,personal):
        if n==0:return np.zeros((0,2))
        pools=[self.off.get(team,self.league),self.de.get(opp,self.league)]
        p=self.players.get(actor,np.zeros((0,2)))
        strength=.5*len(p)/(len(p)+50) if personal else 0.
        # Whole observed catch/yard pairs retain incompletion zeros and tails.
        weights=np.array([(1-strength)/2,(1-strength)/2,strength])
        pools.append(p if len(p) else self.league)
        out=np.empty((n,2));choice=rng.choice(3,size=n,p=weights)
        for i,v in enumerate(pools):
            ix=np.flatnonzero(choice==i)
            if len(ix):out[ix]=v[rng.integers(len(v),size=len(ix))]
        return out

def matrix(g,role):
    a=g.loc[g.population.eq(role)]
    if a.duplicated(["draw","actor_id"]).any():raise ValueError("Duplicate opportunities")
    v=a.pivot(index="draw",columns="actor_id",values="opportunities").sort_index()
    if v.isna().any().any() or not np.array_equal(v.index.to_numpy(),np.arange(len(v))):raise ValueError("Incomplete paths")
    counts=v.to_numpy(float)
    if (counts<0).any() or not np.equal(counts,np.floor(counts)).all():raise ValueError("Invalid counts")
    return list(v.columns),counts.astype(int)

def simulate(g,team,opp,models,rng,personal):
    ids={};counts={}
    for role in (QB,TARGET,RUN):ids[role],counts[role]=matrix(g,role)
    n=len(counts[QB]);out={k:np.zeros((n,len(ids[k]),len(METRICS[k]))) for k in ids}
    if (counts[TARGET].sum(axis=1)>counts[QB].sum(axis=1)).any():raise ValueError("Targets exceed QB slots")
    for i in range(n):
        slots=np.repeat(np.arange(len(ids[QB])),counts[QB][i]);rng.shuffle(slots)
        pos=0
        for j,actor in enumerate(ids[TARGET]):
            k=counts[TARGET][i,j]
            d=models[TARGET].sample(team,opp,actor,k,rng,personal)
            out[TARGET][i,j]=d.sum(axis=0)
            np.add.at(out[QB][i],slots[pos:pos+k],d);pos+=k
        for j,actor in enumerate(ids[RUN]):
            d=models[RUN].sample(team,opp,actor,counts[RUN][i,j],rng,personal)
            out[RUN][i,j,0]=d[:,1].sum()
    if not np.allclose(out[QB].sum(axis=1),out[TARGET].sum(axis=1)):raise ValueError("QB receiver reconciliation")
    if (out[TARGET][:,:,0]>counts[TARGET]).any() or (out[QB][:,:,0]>counts[QB]).any():raise ValueError("Impossible completions")
    return ids,out

def actual_matrix(t,u,role,ids):
    g=u if role==RUN else t
    actor="qb_id" if role==QB else "actor_id"
    a=g.groupby(actor)[["catch","yards"]].sum()
    a.loc[OTHER]=a.loc[~a.index.isin(ids)].sum()
    a=a.reindex(ids,fill_value=0)
    return a[["yards"] if role==RUN else ["catch","yards"]].to_numpy(float)

def baseline(h,team,game_ids,role,ids,rng,n):
    t=h[TARGET].loc[h[TARGET].team.eq(team)];u=h[RUN].loc[h[RUN].team.eq(team)]
    a=np.stack([actual_matrix(t.loc[t.game_id.eq(g)],u.loc[u.game_id.eq(g)],role,ids) for g in game_ids])
    return a[rng.integers(len(a),size=n)],a[-3:].mean(axis=0)

def evaluate(frames,schedule,player,family,tiers):
    rows=[];saved=[];audit=[]
    player=player.loc[player.variant.eq("shared_game")]
    family=family.loc[family.variant.eq("context_units")]
    tiers=tiers.loc[tiers.variant.eq("shared_game"),["game_id","team","population","actor_id","tier"]]
    if tiers.duplicated(["game_id","team","population","actor_id"]).any():raise ValueError("Duplicate tiers")
    tier_lookup=tiers.set_index(["game_id","team","population","actor_id"]).tier.to_dict()
    schedule=schedule.copy();schedule["gameday"]=pd.to_datetime(schedule.gameday)
    for (year,week),games in schedule.loc[schedule.game_id.isin(player.game_id)].groupby(["season","week"]):
        cut=games.gameday.min();hist={k:prior(v,year,week,cut) for k,v in frames.items()}
        models={k:Execution(v) for k,v in hist.items()}
        pg=player.loc[player.game_id.isin(games.game_id)]
        for r in games.itertuples(index=False):
            f=family.loc[family.game_id.eq(r.game_id)].sort_values("draw")
            w=f.weight.to_numpy(float);n=len(w)
            if n!=64 or not np.isclose(w.sum(),1):raise ValueError("Invalid weights")
            for team,opp in ((r.home_team,r.away_team),(r.away_team,r.home_team)):
                g=pg.loc[pg.game_id.eq(r.game_id)&pg.team.eq(team)]
                if g.empty:continue
                t=frames[TARGET].loc[frames[TARGET].game_id.eq(r.game_id)&frames[TARGET].team.eq(team)]
                u=frames[RUN].loc[frames[RUN].game_id.eq(r.game_id)&frames[RUN].team.eq(team)]
                h=schedule.loc[(schedule.home_team.eq(team)|schedule.away_team.eq(team))]
                h=prior(h,year,week,cut).loc[lambda z:z.season.ge(year-1)].sort_values(["gameday","game_id"]).tail(8)
                # Missing realized outcomes must not be silently counted as zero.
                if any(not np.isfinite(v[["catch","yards"]].to_numpy(float)).all() for v in (t,u)) or len(h)<3:
                    audit.append({"game_id":r.game_id,"team":team,"reason":"missing_outcomes_or_history"});continue
                good=[]
                for gid in h.game_id:
                    a=[v.loc[v.game_id.eq(gid)&v.team.eq(team)] for v in hist.values()]
                    if all(np.isfinite(v[["catch","yards"]].to_numpy(float)).all() for v in a):good.append(gid)
                if len(good)<3:
                    audit.append({"game_id":r.game_id,"team":team,"reason":"incomplete_baseline"});continue
                seed=42+sum((i+1)*ord(c) for i,c in enumerate(r.game_id+team))
                ids,a=simulate(g,team,opp,models,np.random.default_rng(seed),False)
                _,b=simulate(g,team,opp,models,np.random.default_rng(seed),True)
                for role in METRICS:
                    y=actual_matrix(t,u,role,ids[role])
                    base,mean=baseline(hist,team,good,role,ids[role],np.random.default_rng(seed+1),n)
                    for name,d,weights in (("history_draws",base,np.full(n,1/n)),("recent_mean",np.tile(mean,(n,1,1)),np.full(n,1/n)),("script_units",a[role],w),("script_player",b[role],w)):
                        for j,actor in enumerate(ids[role]):
                            tier=tier_lookup[(r.game_id,team,role,actor)]
                            for m,metric in enumerate(METRICS[role]):
                                v=d[:,j,m];p=float(weights@v);actual=float(y[j,m])
                                rows.append(dict(season=int(year),game_id=r.game_id,team=team,actor_id=actor,tier=tier,metric=metric,variant=name,actual=actual,pred=p,mae=abs(p-actual),crps=crps(v,weights,actual)))
                        if name=="script_player":
                            for m,metric in enumerate(METRICS[role]):
                                q=pd.DataFrame(d[:,:,m],columns=ids[role]);q["draw"]=np.arange(n);q=q.melt(id_vars="draw",var_name="actor_id",value_name="value")
                                q["game_id"]=r.game_id;q["team"]=team;q["metric"]=metric;saved.append(q)
        print("EXECUTION_WEEK",year,week,len(games),flush=True)
    return pd.DataFrame(rows),pd.concat(saved,ignore_index=True),audit

def summarize(x):
    out=[];rng=np.random.default_rng(42)
    for (year,metric,tier),g in x.groupby(["season","metric","tier"]):
        p=g.pivot(index=["game_id","team","actor_id"],columns="variant",values=["mae","crps"])
        if p.isna().any().any():raise ValueError("Unmatched variants")
        for loss in ("mae","crps"):
            base="recent_mean" if loss=="mae" else "history_draws"
            for variant in ("history_draws","recent_mean","script_units","script_player"):
                d=(p[loss][variant]-p[loss][base]).groupby(level="game_id").agg(["sum","count"])
                ix=rng.integers(len(d),size=(1000,len(d)))
                boot=d["sum"].to_numpy()[ix].sum(axis=1)/d["count"].to_numpy()[ix].sum(axis=1)
                out.append(dict(season=int(year),metric=metric,tier=tier,loss=loss,variant=variant,player_games=len(p),error=float(p[loss][variant].mean()),delta_vs_baseline_95=np.quantile(boot,[.025,.975]).tolist()))
    return out

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--end",type=int,required=True);a=ap.parse_args()
    configure_cache(Path(".nfl_cache"));out=Path("reports/script_execution");out.mkdir(parents=True,exist_ok=True)
    fs={TARGET:[],RUN:[]};ss=[]
    for year in range(2020,a.end+1):
        s=normalize_schedule(load_nflverse_schedules([year]).to_pandas());s=s.loc[s.game_type.eq("REG")&s.home_score.notna()&s.away_score.notna()]
        p=nfl.load_pbp([year]).select(list(dict.fromkeys(CORE+["qtr","receiving_yards"]))).to_pandas()
        for k,v in outcomes(p,s).items():fs[k].append(v)
        ss.append(s)
    x,d,audit=evaluate({k:pd.concat(v,ignore_index=True) for k,v in fs.items()},pd.concat(ss,ignore_index=True),
        pd.read_parquet("reports/script_player/player_draws.parquet"),pd.read_parquet("reports/script_family_volume/family_draws.parquet"),pd.read_parquet("reports/script_player/player_metrics.parquet"))
    r=summarize(x);x.to_parquet(out/"player_metrics.parquet",index=False);d.to_parquet(out/"execution_draws.parquet",index=False);pd.DataFrame(r).to_csv(out/"comparisons.csv",index=False)
    (out/"report.json").write_text(json.dumps({"results":r,"excluded":audit,"limitations":["Identified-target primary receiver completions and yardage only; QB target passing yards are NOT official passing yards. Designed rush play yards exclude scrambles and kneels. Missing outcomes excluded, not zero.","Random target-to-QB slot pairing conserves totals but does not model QB-receiver chemistry, depth, sacks, interceptions or scoring consistency. Donor catch/yard pairs and independent rush yards do not ensure path touchdown/field/score reconciliation.","Prior-only player candidate support, no active roster or injuries. 64 draws, fixed shrinkage, repeated retrospective 2025–26. No deployment."]},indent=2)+"\n")
    print("SCRIPT_EXECUTION_HIGH",json.dumps([v for v in r if v["tier"]=="high"]),flush=True)
    print("SCRIPT_EXECUTION_EXCLUSIONS",len(audit),flush=True)
if __name__=="__main__":main()
