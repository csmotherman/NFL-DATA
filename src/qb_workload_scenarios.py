"""QB workload scenarios using timestamp-qualified depth charts.
Same team dropback draws across variants; rank distributions learned only
from earlier weeks and dates. Not confirmed starting or active status.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import nflreadpy as nfl
from football_facts import CORE
from player_opportunity_research import opportunity_ledger,UNKNOWN
from script_player_allocation import OTHER,crps
from regulation_prototype import prior
from nfl_edge import configure_cache,normalize_schedule
from schedule_loader import load_nflverse_schedules

def rank_ids(row):
    if row is None or row.status!="ok" or pd.isna(row.top_qb):return []
    ids=[str(a) for a in row.candidate_ids if pd.notna(a)]
    if not ids or ids[0]!=str(row.top_qb) or len(set(ids))!=len(ids):return []
    return ids[:2]

def rank_vector(actual,ids):
    n=float(actual.sum())
    if not ids or n<=0:return None
    a=float(actual.get(ids[0],0))
    b=float(actual.get(ids[1],0)) if len(ids)>1 else 0.
    return np.array([a,b,n-a-b])/n

def collapse_ranks(p,ids):
    p=np.asarray(p,float).copy()
    if len(ids)==1:p[...,2]+=p[...,1];p[...,1]=0
    if not np.allclose(p.sum(axis=-1),1) or (p<0).any():raise ValueError("Invalid QB shares")
    return p

def allocate_rank(db,ids,support,history,rng,variant):
    # Modest prior fallback until at least 30 earlier covered charts exist.
    anchor=np.array([.90,.08,.02])
    if len(history)>=30:
        anchor=(history.sum(axis=0)+20*anchor)/(len(history)+20)
    p=np.tile(anchor,(len(db),1))
    if variant=="rank_scenarios" and len(history)>=30:
        donor=history[rng.integers(len(history),size=len(db))]
        # Keep donor shares concentrated to model a whole-game starter scenario.
        p=.10*p+.90*donor
    p=collapse_ranks(p,ids)
    out=np.zeros((len(db),len(support)),int)
    for j,(n,q) in enumerate(zip(db,p)):
        a=rng.multinomial(int(n),q)
        out[j,support.index(ids[0])]=a[0]
        if len(ids)>1:out[j,support.index(ids[1])]=a[1]
        out[j,support.index(OTHER)]=a[2]
    if not np.array_equal(out.sum(axis=1),db):raise ValueError("QB conservation failure")
    return out

def evaluate(ledger,schedule,chart,player,family):
    chart=chart.loc[chart.hours_before_kickoff.eq(1)].copy()
    if chart.duplicated(["game_id","team"]).any():raise ValueError("Duplicate chart")
    lookup={(r.game_id,r.team):r for r in chart.itertuples(index=False)}
    truth={(gid,team):g.groupby("actor_id").opportunities.sum() for (gid,team),g in ledger.groupby(["game_id","team"])}
    schedule=schedule.copy();schedule["gameday"]=pd.to_datetime(schedule.gameday)
    dates=schedule.set_index("game_id")
    hist=[]
    for (gid,team),r in lookup.items():
        if gid not in dates.index or (gid,team) not in truth:continue
        ids=rank_ids(r);v=rank_vector(truth[(gid,team)],ids)
        if v is not None:
            s=dates.loc[gid]
            hist.append(dict(game_id=gid,team=team,season=int(s.season),week=int(s.week),gameday=s.gameday,p0=v[0],p1=v[1],p2=v[2]))
    h=pd.DataFrame(hist)
    p=player.loc[player.variant.eq("shared_game")&player.population.eq("dropbacks")]
    family=family.loc[family.variant.eq("context_units")]
    rows=[];saved=[];audit=[]
    for (year,week),g in schedule.loc[schedule.game_id.isin(p.game_id)].groupby(["season","week"]):
        cut=g.gameday.min();train=prior(h,year,week,cut)[["p0","p1","p2"]].to_numpy(float)
        for r in g.itertuples(index=False):
            f=family.loc[family.game_id.eq(r.game_id)].sort_values("draw")
            w=f.weight.to_numpy(float)
            if len(w)!=64 or not np.isclose(w.sum(),1):raise ValueError("Invalid weights")
            for side,team in (("home",r.home_team),("away",r.away_team)):
                z=p.loc[p.game_id.eq(r.game_id)&p.team.eq(team)]
                if z.empty:raise ValueError("Missing saved QB paths")
                old=z.pivot(index="draw",columns="actor_id",values="opportunities").sort_index()
                db=f[side+"_db"].to_numpy(int)
                if not np.array_equal(old.sum(axis=1).to_numpy(),db):raise ValueError("Saved dropback mismatch")
                chartrow=lookup.get((r.game_id,team));ids=rank_ids(chartrow)
                support=sorted((set(old.columns)|set(ids))-{OTHER})+[OTHER]
                baseline=old.reindex(columns=support,fill_value=0).to_numpy(int)
                actual=truth[(r.game_id,team)]
                y=actual.reindex(support,fill_value=0).to_numpy(float)
                y[-1]+=float(actual.loc[~actual.index.isin(support)].sum())
                if y.sum()<=0:raise ValueError("No realized dropbacks")
                variants={"historical_share":baseline}
                seed=2026+sum((i+1)*ord(c) for i,c in enumerate(r.game_id+team))
                for name in ("rank_mean","rank_scenarios"):
                    variants[name]=allocate_rank(db,ids,support,train,np.random.default_rng(seed),name) if ids else baseline.copy()
                covered=bool(ids)
                top=support.index(ids[0]) if covered else None
                changed=bool(covered and chartrow.changed==True)
                for name,d in variants.items():
                    pred=w@d
                    tv=.5*np.abs(pred/pred.sum()-y/y.sum()).sum()
                    score=float(np.mean([crps(d[:,j].astype(float),w,y[j]) for j in range(len(support))]))
                    row=dict(season=int(year),week=int(week),game_id=r.game_id,team=team,variant=name,covered=covered,changed=changed,train_charts=len(train),tv=float(tv),count_mae=float(np.abs(pred-y).sum()/2),mean_actor_crps=score,other_actual=float(y[-1]),other_pred=float(pred[-1]))
                    if covered:
                        row.update(top_mae=float(abs(pred[top]-y[top])),top_crps=crps(d[:,top].astype(float),w,y[top]),top_dominant_brier=float((w@(d[:,top]>=.6*db)-(y[top]>=.6*y.sum()))**2))
                    rows.append(row)
                    if name=="rank_scenarios":
                        a=pd.DataFrame(d,columns=support);a["draw"]=f.draw.to_numpy()
                        a=a.melt(id_vars="draw",var_name="actor_id",value_name="opportunities")
                        a["game_id"]=r.game_id;a["team"]=team;a["population"]="dropbacks";a["variant"]=name;saved.append(a)
                audit.append(dict(game_id=r.game_id,team=team,covered=covered,chart_status=chartrow.status if chartrow else "missing",injury_status=chartrow.top_status if chartrow else "UNKNOWN",train_charts=len(train),top_ids=ids))
        print("QB_WORKLOAD_WEEK",year,week,len(g),len(train),flush=True)
    return pd.DataFrame(rows),pd.concat(saved,ignore_index=True),audit

def summarize(x):
    rng=np.random.default_rng(42);out=[]
    for year,g in x.groupby("season"):
        for label,h in (("all",g),("covered",g.loc[g.covered]),("changed",g.loc[g.changed])):
            if h.empty:continue
            b=h.loc[h.variant.eq("historical_share")].set_index(["game_id","team"])
            for name,v in h.groupby("variant"):
                v=v.set_index(["game_id","team"])
                if set(v.index)!=set(b.index):raise ValueError("Unmatched samples")
                row=dict(season=int(year),group=label,variant=name,team_games=len(v))
                for metric in ("tv","count_mae","mean_actor_crps","top_mae","top_crps","top_dominant_brier"):
                    ok=v[metric].notna()&b.reindex(v.index)[metric].notna()
                    if not ok.any():continue
                    a=v.loc[ok,metric];base=b.reindex(a.index)[metric]
                    d=(a-base).groupby(level="game_id").agg(["sum","count"])
                    ix=rng.integers(len(d),size=(1000,len(d)))
                    boot=d["sum"].to_numpy()[ix].sum(axis=1)/d["count"].to_numpy()[ix].sum(axis=1)
                    row[metric]=float(a.mean());row[metric+"_delta_95"]=np.quantile(boot,[.025,.975]).tolist()
                out.append(row)
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument("--end",type=int,required=True);a=p.parse_args()
    configure_cache(Path(".nfl_cache"));out=Path("reports/qb_workload");out.mkdir(parents=True,exist_ok=True)
    fs=[];ss=[]
    for year in range(2023,a.end+1):
        s=normalize_schedule(load_nflverse_schedules([year]).to_pandas());s=s.loc[s.game_type.eq("REG")&s.home_score.notna()&s.away_score.notna()]
        raw=nfl.load_pbp([year]).select(CORE+["qtr"]).to_pandas()
        raw=raw.loc[raw.season_type.eq("REG")&raw.game_id.isin(s.game_id)&raw.qtr.between(1,4)]
        l,_=opportunity_ledger(raw);fs.append(l.loc[l.population.eq("dropbacks")]);ss.append(s)
    x,d,audit=evaluate(pd.concat(fs,ignore_index=True),pd.concat(ss,ignore_index=True),
        pd.read_parquet("reports/qb_availability/asof_candidates.parquet"),
        pd.read_parquet("reports/script_player/player_draws.parquet"),pd.read_parquet("reports/script_family_volume/family_draws.parquet"))
    r=summarize(x);x.to_parquet(out/"metrics.parquet",index=False);d.to_parquet(out/"qb_draws.parquet",index=False);pd.DataFrame(r).to_csv(out/"comparisons.csv",index=False)
    (out/"report.json").write_text(json.dumps({"results":r,"audit":audit,"limitations":["Timestamp-qualified chart candidates one hour pregame, not confirmed starters. 2025–26 injury update timestamps unavailable; unknown is not healthy. Retained revisions may be incomplete.","Earlier-week/date rank share vectors; fixed fallback and shrinkage. Chartless games retain historical model. Changed QB group is retrospective diagnostic only. Same total simulated dropbacks, no current outcomes in forecasts.","Rank 3+ pooled in OTHER; no individual predictions for those players. No player execution rerun, yards, touchdowns, scoring reconciliation or independent prospective validation. No promotion."]},indent=2)+"\n")
    print("QB_WORKLOAD_RESULTS",json.dumps(r),flush=True)
if __name__=="__main__":main()
