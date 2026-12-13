"""Allocate game-script opportunity counts to prior-only player candidates.

One shared historical team-game donor per simulated path captures correlated
workload shifts across roles. Explicit OTHER and unattributed bins. No current
roster, injury or observed test game usage enters a forecast.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import nflreadpy as nfl
from football_facts import CORE
from player_opportunity_research import opportunity_ledger,UNKNOWN
from regulation_prototype import prior
from nfl_edge import configure_cache,normalize_schedule
from schedule_loader import load_nflverse_schedules

ROLES=("dropbacks","identified_targets","designed_rushes")
OTHER="__OTHER__"

def profile(ledger,game_ids,role):
    h=ledger.loc[ledger.population.eq(role)]
    ids=sorted(set(h.actor_id.astype(str))|{UNKNOWN})
    if OTHER in ids:raise ValueError("Reserved actor identifier")
    ids.append(OTHER)
    v=h.pivot(index="game_id",columns="actor_id",values="opportunities").reindex(index=game_ids,columns=ids).fillna(0).to_numpy(float)
    n=v[-3:].sum(axis=0)[:-1]+.5
    base=np.r_[.95*n/n.sum(),.05]
    # Preserve actual joint share vectors; empty roles revert to the prior.
    denom=v.sum(axis=1,keepdims=True)
    hist=np.divide(v,denom,out=np.tile(base,(len(v),1)),where=denom>0)
    return ids,base,hist,v

def truth_vector(ledger,role,ids):
    y=ledger.loc[ledger.population.eq(role)].groupby("actor_id").opportunities.sum()
    out=y.reindex(ids,fill_value=0).to_numpy(float)
    out[-1]+=float(y.loc[~y.index.isin(ids)].sum())
    return out

def allocate(db,run,profiles,rng,variant):
    db=np.asarray(db,int);run=np.asarray(run,int);n=len(db)
    if len(run)!=n or (db<0).any() or (run<0).any():raise ValueError("Invalid family counts")
    q,t,r=[profiles[k] for k in ROLES]
    # Number of identified targets is nested under analytical dropbacks.
    denom=q[3].sum(axis=1);targets=t[3].sum(axis=1)
    if (targets>denom).any():raise ValueError("Historical targets exceed dropbacks")
    rate=(targets[-3:].sum()+20*.84)/(denom[-3:].sum()+20)
    idx=rng.integers(len(denom),size=n)
    hist_rate=np.divide(targets,denom,out=np.full(len(denom),rate),where=denom>0)
    p=np.full(n,rate) if variant=="fixed_share" else .5*rate+.5*hist_rate[idx]
    target=rng.binomial(db,np.clip(p,0,1))
    out={}
    for role,count,prof in zip(ROLES,(db,target,run),(q,t,r)):
        ids,base,hist,_=prof
        probabilities=np.tile(base,(n,1)) if variant=="fixed_share" else .5*base+.5*hist[idx]
        draws=np.stack([rng.multinomial(int(k),v/v.sum()) for k,v in zip(count,probabilities)])
        if not np.array_equal(draws.sum(axis=1),count):raise ValueError("Player opportunity conservation failed")
        out[role]=(ids,draws)
    if (target>db).any():raise ValueError("Target allocation exceeds dropbacks")
    return out

def crps(d,w,y):
    return float(w@abs(d-y)-.5*(w@abs(d[:,None]-d[None,:])@w))

def evaluate(ledger,schedule,family):
    rows=[];saved=[];audits=[]
    family=family.loc[family.variant.eq("context_units")].copy()
    if family.duplicated(["game_id","draw"]).any():raise ValueError("Duplicate family draws")
    schedule=schedule.copy();schedule["gameday"]=pd.to_datetime(schedule.gameday)
    teamgames=pd.concat([schedule.rename(columns={"home_team":"team"}),schedule.rename(columns={"away_team":"team"})],ignore_index=True)[["game_id","team","season","week","gameday"]]
    for (year,week),g in schedule.loc[schedule.game_id.isin(family.game_id)].groupby(["season","week"]):
        history=prior(teamgames,year,week,g.gameday.min())
        history=history.loc[history.season.ge(year-1)]
        for match in g.itertuples(index=False):
            a=family.loc[family.game_id.eq(match.game_id)].sort_values("draw")
            if len(a)!=64 or not np.array_equal(a.draw.to_numpy(),np.arange(64)):raise ValueError("Missing family support")
            w=a.weight.to_numpy(float)
            if (w<0).any() or not np.isclose(w.sum(),1):raise ValueError("Invalid path weights")
            for side,team in (("home",match.home_team),("away",match.away_team)):
                hist=history.loc[history.team.eq(team)].sort_values(["gameday","game_id"]).tail(8)
                if len(hist)<3:
                    audits.append({"game_id":match.game_id,"team":team,"reason":"insufficient_history"});continue
                h=ledger.loc[ledger.team.eq(team)&ledger.game_id.isin(hist.game_id)]
                actual=ledger.loc[ledger.team.eq(team)&ledger.game_id.eq(match.game_id)]
                if h.empty or actual.empty:raise ValueError("Missing team ledger")
                profiles={k:profile(h,hist.game_id.tolist(),k) for k in ROLES}
                seed=42+int(year)*100000+int(week)*1000+sum((i+1)*ord(c) for i,c in enumerate(match.game_id+team))
                for name in ("fixed_share","shared_game"):
                    pred=allocate(a[side+"_db"].to_numpy(),a[side+"_run"].to_numpy(),profiles,np.random.default_rng(seed),name)
                    for k,(ids,d) in pred.items():
                        y=truth_vector(actual,k,ids);mean=w@d
                        prior_count=profiles[k][3][-3:].mean(axis=0)
                        for j,actor in enumerate(ids):
                            tier="other" if actor in (OTHER,UNKNOWN) else "high" if prior_count[j]>=(10 if k!="identified_targets" else 5) else "regular" if prior_count[j]>=1 else "low"
                            rows.append({"season":int(year),"game_id":match.game_id,"team":team,"population":k,"actor_id":actor,"tier":tier,"variant":name,"actual":float(y[j]),"pred":float(mean[j]),"mae":float(abs(mean[j]-y[j])),"crps":crps(d[:,j].astype(float),w,y[j])})
                        z=pd.DataFrame(d,columns=ids);z["draw"]=a.draw.to_numpy()
                        z=z.melt(id_vars="draw",var_name="actor_id",value_name="opportunities")
                        z["game_id"]=match.game_id;z["team"]=team;z["season"]=year;z["population"]=k;z["variant"]=name;saved.append(z)
        print("SCRIPT_PLAYER_WEEK",year,week,len(g),flush=True)
    return pd.DataFrame(rows),pd.concat(saved,ignore_index=True),audits

def summarize(x):
    rows=[];rng=np.random.default_rng(42)
    for (year,role,tier),g in x.groupby(["season","population","tier"]):
        key=["game_id","team","actor_id"]
        p=g.pivot(index=key,columns="variant",values=["mae","crps"])
        if p.isna().any().any():raise ValueError("Unmatched player forecasts")
        for metric in ("mae","crps"):
            a=p[metric]["fixed_share"];b=p[metric]["shared_game"]
            d=(b-a).groupby(level="game_id").agg(["sum","count"])
            ix=rng.integers(len(d),size=(1000,len(d)))
            boot=d["sum"].to_numpy()[ix].sum(axis=1)/d["count"].to_numpy()[ix].sum(axis=1)
            rows.append({"season":int(year),"population":role,"tier":tier,"metric":metric,"player_games":len(p),"games":len(d),"fixed_share":float(a.mean()),"shared_game":float(b.mean()),"delta_95":np.quantile(boot,[.025,.975]).tolist()})
    return rows

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--end",type=int,required=True);ap.add_argument("--output",default="reports/script_player");a=ap.parse_args()
    configure_cache(Path(".nfl_cache"));out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    fs=[];ss=[]
    for year in range(2020,a.end+1):
        s=normalize_schedule(load_nflverse_schedules([year]).to_pandas());s=s.loc[s.game_type.eq("REG")&s.home_score.notna()&s.away_score.notna()]
        p=nfl.load_pbp([year]).select(CORE+["qtr"]).to_pandas()
        p=p.loc[p.season_type.eq("REG")&p.game_id.isin(s.game_id)&p.qtr.between(1,4)]
        g,_=opportunity_ledger(p);fs.append(g);ss.append(s)
    x,d,excluded=evaluate(pd.concat(fs,ignore_index=True),pd.concat(ss,ignore_index=True),pd.read_parquet("reports/script_family_volume/family_draws.parquet"))
    r=summarize(x);x.to_parquet(out/"player_metrics.parquet",index=False);d.to_parquet(out/"player_draws.parquet",index=False);pd.DataFrame(r).to_csv(out/"comparisons.csv",index=False)
    print("SCRIPT_PLAYER_RESULTS",json.dumps(r),flush=True)
    (out/"report.json").write_text(json.dumps({"results":r,"excluded_team_games":excluded,"limitations":["Regulation analytical opportunities, not official attempts, carries or receptions. Named candidates prior eight team games, explicit OTHER and unknown bins, no current lineup or injury input.","Same family path counts and weights; targets nested within dropbacks, QB and run counts conserved. Shared donor is a historical workload proxy, not a causal game-level model; no play-level receiver/QB pairing, scoring or yardage coherence.","Fixed 50% share mixture, 5% OTHER, .5 pseudocount and target-rate prior exploratory; only 64 paths. No untouched forward validation, no production promotion."]},indent=2)+"\n")
if __name__=="__main__":main()
