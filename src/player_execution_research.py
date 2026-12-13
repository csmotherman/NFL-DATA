"""Conditional player execution: usage is a separate process.

Evaluate players on actual identified targets or designed rush opportunities.
Actor and family are conditional inputs, never future pregame information.
All rolling execution features use only earlier game dates and weeks.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import nflreadpy as nfl
from play_matchup_research import COLS,prepare,STATE
from tactical_matchup_research import estimator
from nfl_edge import configure_cache,normalize_schedule
from schedule_loader import load_nflverse_schedules

KEY=["game_id","season","week","gameday","team","opponent_team","actor_id"]
TASKS={"receiver":["catch","epa","receiving_yards"],"rusher":["epa","rushing_yards"]}
WINDOWS=(3,8,16)
def make_tasks(raw,schedule):
    p=prepare(raw,schedule)
    r=p.loc[p.target_observed&p.receiver_player_id.notna()].copy()
    r["actor_id"]=r.receiver_player_id.astype("string")
    r["catch"]=pd.to_numeric(r.complete_pass,errors="coerce").where(r.complete_pass.isin([0,1]))
    # Primary receiver's source receiving yards; incomplete attempts are zero,
    # but missing completed yardage is unknown, not zero. Lateral recipients
    # are outside this target-actor conditional outcome.
    ry=pd.to_numeric(r.receiving_yards,errors="coerce")
    r["receiving_yards"]=ry.where(r.catch.eq(1),0).where(r.catch.notna())
    u=p.loc[p.family.eq("designed_run")&p.rusher_player_id.notna()].copy()
    u["actor_id"]=u.rusher_player_id.astype("string")
    # Play yards, not official credited rush yards (laterals/penalties differ).
    u["rushing_yards"]=pd.to_numeric(u.yards_gained,errors="coerce")
    return {"receiver":r,"rusher":u}

def facts(p,metric,side):
    keys=["game_id","season","week","gameday",side]
    return p.groupby(keys,observed=True)[metric].agg(["sum","count"]).reset_index()

def attach(p,metric):
    tables={side:facts(p,metric,side) for side in ("team","opponent_team","actor_id")}
    games=p[KEY].drop_duplicates()
    frames=[]
    for (year,week),test in games.groupby(["season","week"]):
        cutoff=test.gameday.min()
        z=test.copy()
        for side,tab in tables.items():
            h=tab.loc[tab.gameday.lt(cutoff)&tab.season.ge(year-2)&((tab.season<year)|(tab.season.eq(year)&tab.week.lt(week)))].sort_values(["gameday","game_id"])
            if side=="team":
                n=h["count"].sum()
                avg=h["sum"].sum()/n if n else np.nan
            if not np.isfinite(avg):break
            windows=WINDOWS if side=="actor_id" else (8,)
            for w in windows:
                a=h.groupby(side,sort=False).tail(w).groupby(side)[["sum","count"]].sum().reset_index()
                prefix=f"{side}_{w}"
                # Fixed 50-opportunity league prior; keep evidence explicitly.
                a[prefix]=(a["sum"]+50*avg)/(a["count"]+50)
                a[prefix+"_n"]=np.log1p(a["count"])
                z=z.merge(a[[side,prefix,prefix+"_n"]],on=side,how="left",validate="many_to_one")
                z[prefix]=z[prefix].fillna(avg);z[prefix+"_n"]=z[prefix+"_n"].fillna(0)
        else:
            frames.append(z)
    if not frames:raise ValueError("No prior history")
    return p.merge(pd.concat(frames,ignore_index=True),on=KEY,validate="many_to_one")

def evaluate(p,role,metric):
    x=attach(p,metric);x=x.loc[x[metric].notna()].copy();rows=[]
    binary=metric=="catch"
    unit=["team_8","team_8_n","opponent_team_8","opponent_team_8_n"]
    models={"state":[],"state_units":unit}
    for w in WINDOWS:models[f"player_{w}"]=unit+[f"actor_id_{w}",f"actor_id_{w}_n"]
    for y in sorted(x.season.unique()):
        if y<2023:continue
        tr=x.loc[x.season.lt(y)];te=x.loc[x.season.eq(y)]
        if len(tr)<500 or len(te)<100:continue
        actual=te[metric].to_numpy(float)
        for name,num in models.items():
            cols=STATE+num
            model=estimator(STATE,num,binary).fit(tr[cols],tr[metric])
            pred=np.clip(model.predict_proba(te[cols])[:,1],.001,.999) if binary else model.predict(te[cols])
            z=te[["game_id","team","actor_id","season"]].copy()
            z["role"]=role;z["metric"]=metric;z["variant"]=name;z["actual"]=actual;z["pred"]=pred
            z["loss"]=-(actual*np.log(pred)+(1-actual)*np.log(1-pred)) if binary else (actual-pred)**2
            rows.append(z)
    return pd.concat(rows,ignore_index=True)

def summarize(x):
    rng=np.random.default_rng(42);rows=[]
    for (season,role,metric),g in x.groupby(["season","role","metric"]):
        base=g.loc[g.variant.eq("state_units")].groupby("game_id").loss.agg(["sum","count"])
        for name,v in g.groupby("variant"):
            a=v.groupby("game_id").loss.agg(["sum","count"]).join(base,rsuffix="_base",how="inner")
            if len(a)!=len(base) or not a["count"].eq(a.count_base).all():raise ValueError("Unmatched evaluation")
            n=a["count"].to_numpy();delta=(a["sum"]-a.sum_base).to_numpy()
            ix=rng.integers(0,len(n),size=(500,len(n)));boot=delta[ix].sum(axis=1)/n[ix].sum(axis=1)
            # Actual opportunities are given; this is conditional per-opportunity
            # execution error, not a pregame player production projection.
            pg=v.groupby(["game_id","team","actor_id"])[["actual","pred"]].mean()
            rows.append({"season":int(season),"role":role,"metric":metric,"variant":name,"plays":len(v),"player_games":len(pg),
                         "loss":float(v.loss.mean()),"delta_vs_units":float(delta.sum()/n.sum()),
                         "game_bootstrap_95":[float(t) for t in np.quantile(boot,[.025,.975])],
                         "conditional_player_game_rate_mae":float(np.abs(pg.pred-pg.actual).mean())})
    return rows

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--end",type=int,required=True);ap.add_argument("--output-dir",default="reports/player_execution");a=ap.parse_args()
    configure_cache(Path(".nfl_cache"));out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True)
    frames={k:[] for k in TASKS}
    for y in range(2020,a.end+1):
        s=normalize_schedule(load_nflverse_schedules([y]).to_pandas());s=s.loc[s.game_type.eq("REG")&s.home_score.notna()&s.away_score.notna()]
        p=nfl.load_pbp([y]).select(list(dict.fromkeys(COLS+["rusher_player_id","receiving_yards"]))).to_pandas()
        for role,z in make_tasks(p,s).items():
            frames[role].append(z)
            print("EXECUTION_COVERAGE",json.dumps({"season":y,"role":role,"opportunities":len(z),"observed":{m:int(z[m].notna().sum()) for m in TASKS[role]}}),flush=True)
    losses=[]
    for role,fs in frames.items():
        p=pd.concat(fs,ignore_index=True)
        for m in TASKS[role]:losses.append(evaluate(p,role,m))
    x=pd.concat(losses,ignore_index=True);r=summarize(x)
    x.to_parquet(out/"paired_predictions.parquet",index=False)
    pd.DataFrame(r).to_csv(out/"comparisons.csv",index=False)
    (out/"report.json").write_text(json.dumps({"results":r,"limitations":["Actual actor, identified target or designed run, and pre-snap state are conditional inputs; not pregame workload forecasts.","Primary receiver yards exclude lateral-recipient attribution; rushing play yards are not official credited rushing yards.","Player histories include scheme, teammate and opposition effects; no causal player rating or opponent-strength correction.","Fixed 50-opportunity shrinkage, windows 3/8/16, exploratory annual folds. Earlier dates and weeks only; historical data revisions not archived.","MSE for continuous means; log loss for catch probability. Game bootstrap does not capture serial dependence or model selection. No production promotion."]},indent=2)+"\n")
    print("PLAYER_EXECUTION_RESULTS",json.dumps(r),flush=True)
if __name__=="__main__":main()
