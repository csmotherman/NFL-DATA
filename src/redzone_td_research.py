"""Red-zone and goal-line workload: score-constrained individual TD ablation.

Hold archived team TD totals and player completion/run capacities fixed.
Compare uniform slot allocation, historical goal-area tendency, field-bin
expected TD risk, and historical TD rate. All donor data strictly earlier.
Not official PPR or simulated field-position-specific player opportunities.
"""
from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd
import nflreadpy as nfl
from football_facts import CORE
from football_drive_audit import COLS,scoring_ledger
from data_join_audit import play_masks
from data_contract import normalize_teams
from regulation_prototype import prior
from script_player_execution import tail_games
from script_player_allocation import OTHER,UNKNOWN,crps
from nfl_edge import configure_cache,normalize_schedule
from schedule_loader import load_nflverse_schedules

ROLES={"receptions":"identified_targets","designed_rushes":"designed_rushes"}
ZONES=("goal_1_5","inside_6_10","inside_11_20","outside_20")
KEY=["game_id","team","role","actor_id"]

def zone_labels(distance):
    d=pd.to_numeric(distance,errors="coerce").astype(float)
    return pd.cut(d,[0,5,10,20,100],labels=ZONES).astype("string")

def ledger(raw,s):
    p=raw.loc[raw.season_type.eq("REG")&raw.game_id.isin(s.game_id)&raw.qtr.between(1,4)].copy()
    p=scoring_ledger(p)
    if p.duplicated(["game_id","play_id"]).any():raise ValueError("Duplicate plays")
    p=normalize_teams(p.rename(columns={"posteam":"team","defteam":"opponent_team"}))
    m=play_masks(p)
    # Same six-point event and completion/design run definitions as the
    # archived touchdown allocation module.
    six=((p.team.eq(p.home_team)&p.home_delta.eq(6))|(p.team.eq(p.away_team)&p.away_delta.eq(6))).fillna(False)
    p["zone"]=zone_labels(p.yardline_100)
    p["td"]=six.astype(int)
    p["endzone_proxy"]=(pd.to_numeric(p.air_yards,errors="coerce")>=pd.to_numeric(p.yardline_100,errors="coerce")).astype(float).where(p.air_yards.notna()&p.yardline_100.notna())
    frames=[]
    for role,mask,pid in (("receptions",m["target"],"receiver_player_id"),("designed_rushes",m["designed_rush"],"rusher_player_id")):
        a=p.loc[mask.fillna(False)].copy()
        a["actor_id"]=a[pid].astype("string").fillna(UNKNOWN)
        a["role"]=role
        a["capacity"]=a.complete_pass.eq(1).fillna(False).astype(int) if role=="receptions" else 1
        a["td"]=a.td*a.capacity
        if role!="receptions":a["endzone_proxy"]=np.nan
        frames.append(a[KEY+["season","week","opponent_team","play_id","zone","td","capacity","endzone_proxy"]])
    z=pd.concat(frames,ignore_index=True).merge(s[["game_id","gameday"]],on="game_id",validate="many_to_one")
    z["gameday"]=pd.to_datetime(z.gameday)
    if (z.td>z.capacity).any():raise ValueError("TD capacity violation")
    return z

def weights(h,team,ids,role):
    # Historical target locations include incompletions; the touchdown slot
    # propensity uses completed-target or designed-run capacity only.
    a=h.loc[h.role.eq(role)&h.capacity.eq(1)]
    valid=a.loc[a.zone.notna()]
    if valid.empty:return {k:np.ones(len(ids)) for k in ("goal_area","field_risk","td_history")}
    league=(valid.zone.value_counts().reindex(ZONES,fill_value=0).to_numpy(float)+1)
    league/=league.sum()
    z=valid.groupby("zone",observed=True).td.agg(["sum","count"]).reindex(ZONES,fill_value=0)
    mean=(a.td.sum()+1)/(len(a)+10)
    risk=(z["sum"].to_numpy()+50*mean)/(z["count"].to_numpy()+50)
    t=tail_games(a.loc[a.team.eq(team)],8)
    tc=t.loc[t.zone.notna()].zone.value_counts().reindex(ZONES,fill_value=0).to_numpy(float)
    team_p=(tc+40*league)/(tc.sum()+40)
    team_td=(t.td.sum()+50*mean)/(len(t)+50)
    goal=np.array([1.,.5,.2,0.])
    results={k:[] for k in ("goal_area","field_risk","td_history")}
    for pid in ids:
        v=tail_games(a.loc[a.actor_id.eq(pid)],16) if pid not in (OTHER,UNKNOWN) else a.iloc[:0]
        c=v.loc[v.zone.notna()].zone.value_counts().reindex(ZONES,fill_value=0).to_numpy(float)
        q=(c+30*team_p)/(c.sum()+30)
        results["goal_area"].append((.05+q@goal)/(.05+team_p@goal))
        results["field_risk"].append((q@risk)/(team_p@risk))
        results["td_history"].append(((v.td.sum()+50*team_td)/(len(v)+50))/team_td)
    return {k:np.clip(np.asarray(v),.25,4.) for k,v in results.items()}

def allocate(cap,td,prop,u):
    cap=np.asarray(cap,int);prop=np.asarray(prop,float)
    if (cap<0).any() or not np.isfinite(prop).all() or (prop<=0).any() or td<0 or td>cap.sum():raise ValueError("Invalid allocation inputs")
    slots=np.repeat(np.arange(len(cap)),cap)
    if len(u)!=len(slots):raise ValueError("Random support mismatch")
    # Common random numbers across variants; exponential race yields weighted
    # draws without replacement, ensuring per-player capacity and team mass.
    score=-np.log(np.maximum(u,1e-15))/prop[slots]
    pick=np.argsort(score,kind="stable")[:int(td)]
    d=np.bincount(slots[pick],minlength=len(cap))
    if d.sum()!=td or (d>cap).any():raise ValueError("TD conservation")
    return d

def pivot(a,value):
    v=a.pivot(index="draw",columns="actor_id",values=value).sort_index()
    if len(v)!=64 or not np.array_equal(v.index,np.arange(64)) or v.isna().any().any():raise ValueError("Invalid path support")
    n=v.to_numpy(float)
    if (n<0).any() or not np.equal(n,np.floor(n)).all():raise ValueError("Invalid count")
    return v

def evaluate(z,s,td,ex,player,family,tiers):
    player=player.loc[player.variant.eq("shared_game")&player.population.eq("designed_rushes")]
    ex=ex.loc[ex.metric.eq("receptions")]
    family=family.loc[family.variant.eq("context_units")]
    tiers=tiers.loc[tiers.variant.eq("shared_game")].set_index(["game_id","team","population","actor_id"]).tier
    rows=[];saved=[];audits=[]
    s=s.copy();s["gameday"]=pd.to_datetime(s.gameday)
    # Pre-index source tables rather than scanning every draw for every game.
    old={(gid,team,role):v for (gid,team,role),v in td.loc[td.role.isin(ROLES)].groupby(["game_id","team","role"],sort=False)}
    ec={(gid,team):v for (gid,team),v in ex.groupby(["game_id","team"],sort=False)}
    rc={(gid,team):v for (gid,team),v in player.groupby(["game_id","team"],sort=False)}
    fc={gid:v.sort_values("draw") for gid,v in family.groupby("game_id",sort=False)}
    actual={(gid,team,role):v for (gid,team,role),v in z.groupby(["game_id","team","role"],sort=False)}
    for (year,week),g in s.loc[s.game_id.isin(td.game_id)].groupby(["season","week"]):
        h=prior(z,year,week,g.gameday.min())
        for r in g.itertuples(index=False):
            f=fc[r.game_id];w=f.weight.to_numpy(float)
            if len(w)!=64 or not np.isclose(w.sum(),1) or (w<0).any():raise ValueError("Bad weights")
            for team in (r.home_team,r.away_team):
                for role,pop in ROLES.items():
                    key=(r.game_id,team,role)
                    arch=pivot(old[key],"touchdowns")
                    cap=pivot(ec[key[:2]],"value") if role=="receptions" else pivot(rc[key[:2]],"opportunities")
                    if set(arch.columns)!=set(cap.columns):raise ValueError("TD/capacity actor support mismatch")
                    ids=list(cap.columns);c=cap.to_numpy(int);b=arch.reindex(columns=ids).to_numpy(int)
                    if (b>c).any():raise ValueError("Archived TD exceeds capacity")
                    totals=b.sum(axis=1)
                    prop=weights(h,team,ids,role);prop["uniform"]=np.ones(len(ids))
                    draws={name:np.zeros_like(c) for name in prop}
                    seed=2026+sum((i+1)*ord(v) for i,v in enumerate(r.game_id+team+role))
                    rng=np.random.default_rng(seed)
                    for i in range(len(c)):
                        u=rng.random(c[i].sum())
                        for name,q in prop.items():draws[name][i]=allocate(c[i],totals[i],q,u)
                    # Truth grouped to identical prior-only support; no actual
                    # player can enter a forecast through this step.
                    v=actual.get(key,z.iloc[:0]);a=v.groupby("actor_id").td.sum()
                    y=a.reindex(ids,fill_value=0).to_numpy(float)
                    y[ids.index(OTHER)]+=a.loc[~a.index.isin(ids)].sum()
                    if not np.isclose(y.sum(),a.sum()):raise ValueError("Actual TD partition")
                    for name,d in draws.items():
                        if not np.array_equal(d.sum(axis=1),totals):raise ValueError("Team TD totals changed")
                        for j,pid in enumerate(ids):
                            t=tiers.loc[(r.game_id,team,pop,pid)]
                            q=d[:,j].astype(float);mu=float(w@q);prob=float(w@(q>0))
                            rows.append(dict(season=int(year),week=int(week),game_id=r.game_id,team=team,role=role,actor_id=pid,tier=t,variant=name,actual=float(y[j]),pred=mu,mae=abs(mu-y[j]),crps=crps(q,w,y[j]),any_td_brier=float((prob-(y[j]>0))**2),any_td_prob=prob))
                        if name=="field_risk":
                            a=pd.DataFrame(d,columns=ids);a["draw"]=np.arange(len(c));a=a.melt(id_vars="draw",var_name="actor_id",value_name="touchdowns")
                            a["game_id"]=r.game_id;a["team"]=team;a["role"]=role;saved.append(a)
                    audits.append(dict(season=int(year),game_id=r.game_id,team=team,role=role,team_td_pred=float(w@totals),team_td_actual=float(y.sum())))
        print("REDZONE_WEEK",year,week,len(g),flush=True)
    return pd.DataFrame(rows),pd.concat(saved,ignore_index=True),pd.DataFrame(audits)

def summarize(x):
    rng=np.random.default_rng(42);rows=[]
    for (year,role),g in x.groupby(["season","role"]):
        for tier,v in (("all",g),("high",g.loc[g.tier.eq("high")])):
            if v.empty:continue
            p=v.pivot(index=["game_id","team","actor_id"],columns="variant",values=["mae","crps","any_td_brier"])
            if p.isna().any().any():raise ValueError("Unmatched scores")
            for loss in ("mae","crps","any_td_brier"):
                for name in p[loss]:
                    d=(p[loss][name]-p[loss].uniform).groupby(level="game_id").agg(["sum","count"])
                    ix=rng.integers(len(d),size=(1000,len(d)));boot=d["sum"].to_numpy()[ix].sum(axis=1)/d["count"].to_numpy()[ix].sum(axis=1)
                    rows.append(dict(season=int(year),role=role,tier=tier,loss=loss,variant=name,n=len(p),baseline=float(p[loss].uniform.mean()),error=float(p[loss][name].mean()),delta_95=np.quantile(boot,[.025,.975]).tolist()))
    return rows

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--end",type=int,required=True);a=ap.parse_args()
    configure_cache(Path(".nfl_cache"));out=Path("reports/redzone_td");out.mkdir(parents=True,exist_ok=True)
    fs=[];ss=[]
    for year in range(2020,a.end+1):
        s=normalize_schedule(load_nflverse_schedules([year]).to_pandas());s=s.loc[s.game_type.eq("REG")&s.home_score.notna()&s.away_score.notna()]
        raw=nfl.load_pbp([year]).select(list(dict.fromkeys(COLS+CORE))).to_pandas()
        fs.append(ledger(raw,s));ss.append(s)
    z=pd.concat(fs,ignore_index=True);s=pd.concat(ss,ignore_index=True)
    coverage=z.groupby(["season","role"]).agg(opportunities=("play_id","size"),field_known=("zone","count"),td=("td","sum"),endzone_proxy_known=("endzone_proxy","count")).reset_index()
    v=z.groupby(["season","role","zone"],observed=True).agg(opportunities=("play_id","size"),capacity=("capacity","sum"),td=("td","sum")).reset_index();v["td_per_capacity"]=v.td/v.capacity.replace(0,np.nan)
    x,d,audit=evaluate(z,s,pd.read_parquet("reports/td_allocation/player_td_draws.parquet"),pd.read_parquet("reports/script_execution/execution_draws.parquet"),pd.read_parquet("reports/script_player/player_draws.parquet"),pd.read_parquet("reports/script_family_volume/family_draws.parquet"),pd.read_parquet("reports/script_player/player_metrics.parquet"))
    r=summarize(x);x.to_parquet(out/"metrics.parquet",index=False);d.to_parquet(out/"field_risk_draws.parquet",index=False);audit.to_csv(out/"team_td_audit.csv",index=False);coverage.to_csv(out/"coverage.csv",index=False);v.to_csv(out/"zone_rates.csv",index=False);pd.DataFrame(r).to_csv(out/"comparisons.csv",index=False)
    (out/"report.json").write_text(json.dumps({"results":r,"limitations":["Regulation identified-target completions and designed runs only; end-zone target is an air-yards/location proxy, not official charting. No scrambles or other touchdown families.","Historical completed-target and run scoring-area tendency reweights fixed archived touchdown totals and completion/run capacity. Does not simulate actual red-zone opportunity counts or exact QB-receiver pairing. Team allocation shortfalls inherited unchanged.","Fresh common-random-number uniform comparison, not identical archived player allocations. Fixed shrinkage and risk caps; game bootstrap ignores multiple comparisons and serial dependence. Retrospective 2025–26, no promotion."]},indent=2)+"\n")
    print("REDZONE_COVERAGE",coverage.to_json(orient="records"),flush=True)
    print("REDZONE_RATES",v.loc[v.season.eq(a.end)].to_json(orient="records"),flush=True)
    print("REDZONE_RESULTS",json.dumps([v for v in r if v["tier"]=="high"]),flush=True)
if __name__=="__main__":main()
