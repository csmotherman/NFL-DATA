"""Joint archived player paths scored as partial PPR, with matched full-PPR audit.

Archive is the existing execution + uniform TD allocation, not yet the
personnel-aware or red-zone-weighted engine. Do not silently equate analytical
regulation stats to official full-game stats.
"""
from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd
import nflreadpy as nfl
from sklearn.linear_model import Ridge
from football_facts import CORE
from football_drive_audit import COLS
from football_roles import assign_qb
from data_contract import normalize_teams
from script_player_execution import outcomes,TARGET,RUN
from redzone_td_research import ledger
from script_player_allocation import OTHER,UNKNOWN,crps
from nfl_edge import configure_cache,normalize_schedule
from schedule_loader import load_nflverse_schedules

KEY=["game_id","team","actor_id"]
DRAW=KEY+["draw"]
MODELS={"QB":"adjusted_dvp","RB":"player","WR":"raw_dvp","TE":"usage"}
EXEC={"receptions":1.,"receiving_yards":.1,"rushing_yards":.1,"target_passing_yards":.04}
TD={"receptions":6.,"designed_rushes":6.,"target_completions":4.}

def weighted_components(ex,td):
    x=ex.loc[ex.metric.isin(EXEC),DRAW+["metric","value"]].copy()
    t=td.loc[td.role.isin(TD),DRAW+["role","touchdowns"]].copy()
    if x.duplicated(DRAW+["metric"]).any() or t.duplicated(DRAW+["role"]).any():raise ValueError("Duplicate component")
    if not np.isfinite(x.value).all() or not np.isfinite(t.touchdowns).all() or (t.touchdowns<0).any() or not np.equal(t.touchdowns,np.floor(t.touchdowns)).all():raise ValueError("Invalid component")
    # Team-level conservation: target yards and completions have identical
    # QB and receiver credits; touchdowns reconcile in aggregate.
    for a,b in (("receiving_yards","target_passing_yards"),):
        v=x.loc[x.metric.isin([a,b])].groupby(["game_id","team","draw","metric"]).value.sum().unstack()
        if v.isna().any().any() or not np.allclose(v[a],v[b]):raise ValueError("Passing yardage mismatch")
    v=t.loc[t.role.isin(["receptions","target_completions"])].groupby(["game_id","team","draw","role"]).touchdowns.sum().unstack()
    if v.isna().any().any() or not np.array_equal(v.receptions,v.target_completions):raise ValueError("Passing TD mismatch")
    x["points"]=x.value*x.metric.map(EXEC);t["points"]=t.touchdowns*t.role.map(TD)
    z=pd.concat([x[DRAW+["points"]],t[DRAW+["points"]]],ignore_index=True).groupby(DRAW,observed=True).points.sum().reset_index()
    if not z.groupby(KEY).draw.agg(["size","nunique","min","max"]).eq(pd.Series({"size":64,"nunique":64,"min":0,"max":63})).all().all():raise ValueError("Incomplete archived player paths")
    return z

def actual_partial(raw,s):
    o=outcomes(raw,s);t=o[TARGET].copy();r=o[RUN].copy()
    td=ledger(raw,s)
    p=normalize_teams(raw.rename(columns={"posteam":"team","defteam":"opponent_team"}))
    qb,_=assign_qb(p);p["qb_id"]=qb.fillna(UNKNOWN)
    a=td.loc[td.role.eq("receptions")].merge(p[["game_id","play_id","qb_id"]],on=["game_id","play_id"],validate="one_to_one")
    frames=[]
    for g,pid,pts in ((t,"actor_id",t.catch+.1*t.yards),(t,"qb_id",.04*t.yards),(r,"actor_id",.1*r.yards),
                      (td.loc[td.role.eq("receptions")],"actor_id",6*td.loc[td.role.eq("receptions"),"td"]),
                      (td.loc[td.role.eq("designed_rushes")],"actor_id",6*td.loc[td.role.eq("designed_rushes"),"td"]),(a,"qb_id",4*a.td)):
        v=g[["game_id","team",pid]].rename(columns={pid:"actor_id"}).copy();v["partial_actual"]=pts.to_numpy(float);frames.append(v)
    return pd.concat(frames,ignore_index=True).groupby(KEY,observed=True).partial_actual.sum(min_count=1).reset_index()

def score_paths(z,f):
    f=f.loc[f.variant.eq("context_units"),["game_id","draw","weight"]]
    if f.duplicated(["game_id","draw"]).any() or not np.allclose(f.groupby("game_id").weight.sum(),1):raise ValueError("Invalid weights")
    z=z.merge(f,on=["game_id","draw"],validate="many_to_one")
    if not np.allclose(z.groupby(KEY).weight.sum(),1):raise ValueError("Incomplete weights")
    z["wp"]=z.points*z.weight
    m=z.groupby(KEY,observed=True).wp.sum().rename("sim").reset_index()
    return z,m

def cohort(d,m,truth):
    d=d.loc[d.season.isin([2025,2026])].copy()
    d=d.loc[d.variant.eq(d.position.map(MODELS))].rename(columns={"player_id":"actor_id","pred":"direct"})
    d=d.loc[d.actor_id.notna()&~d.actor_id.isin([OTHER,UNKNOWN])]
    if d.duplicated(KEY).any():raise ValueError("Duplicate direct cohort")
    d=d.merge(m,on=KEY,how="left",validate="one_to_one")
    d=d.merge(truth,on=KEY,how="left",validate="one_to_one")
    d["partial_actual"]=d.partial_actual.fillna(0.)
    d["covered"]=d.sim.notna()
    d["scoring_gap"]=d.actual-d.partial_actual
    return d

def fit_calibration(d):
    # Calibrate only from earlier held-out predictions, not the 2026 outcomes.
    z=d.loc[d.covered].copy()
    z["sim_calibrated"]=np.nan;z["blend"]=np.nan
    for pos,g in z.groupby("position"):
        tr=g.loc[g.season.eq(2025)];te=g.loc[g.season.eq(2026)]
        if len(tr)<50 or te.empty:continue
        for cols,name in ((["sim"],"sim_calibrated"),(["sim","direct"],"blend")):
            model=Ridge(alpha=50).fit(tr[cols],tr.actual)
            z.loc[te.index,name]=model.predict(te[cols])
    return z

def summarize(d):
    rng=np.random.default_rng(42);rows=[]
    for (year,pos),g in d.groupby(["season","position"]):
        covered=g.loc[g.covered].copy()
        if covered.empty:continue
        for sample,h in (("all_matched",covered),("recorded_only",covered.loc[covered.recorded])):
            if h.empty:continue
            for target in ("actual","partial_actual"):
                for name in ("direct","sim","sim_calibrated","blend"):
                    t=h.loc[h[name].notna()]
                    if t.empty:continue
                    err=abs(t[name]-t[target]);base=abs(t.direct-t[target])
                    diff=t.assign(delta=err-base).groupby("game_id").delta.agg(["sum","count"])
                    ix=rng.integers(len(diff),size=(1000,len(diff)))
                    boot=diff["sum"].to_numpy()[ix].sum(axis=1)/diff["count"].to_numpy()[ix].sum(axis=1)
                    rows.append(dict(season=int(year),position=pos,sample=sample,target=target,variant=name,n=len(t),cohort_n=len(g),coverage=float(g.covered.mean()),mae=float(err.mean()),direct_mae=float(base.mean()),bias=float((t[name]-t[target]).mean()),delta_95=np.quantile(boot,[.025,.975]).tolist(),mean_abs_scoring_gap=float(t.scoring_gap.abs().mean())))
    return rows

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--end",type=int,default=2026);a=ap.parse_args()
    configure_cache(Path(".nfl_cache"));out=Path("reports/joint_ppr_audit");out.mkdir(parents=True,exist_ok=True)
    truth=[]
    for year in (2025,a.end):
        s=normalize_schedule(load_nflverse_schedules([year]).to_pandas());s=s.loc[s.game_type.eq("REG")&s.home_score.notna()&s.away_score.notna()]
        p=nfl.load_pbp([year]).select(list(dict.fromkeys(CORE+COLS+["receiving_yards"]))).to_pandas()
        p=p.loc[p.season_type.eq("REG")&p.game_id.isin(s.game_id)]
        truth.append(actual_partial(p,s))
    ex=pd.read_parquet("reports/script_execution/execution_draws.parquet")
    td=pd.read_parquet("reports/td_allocation/player_td_draws.parquet")
    paths,means=score_paths(weighted_components(ex,td),pd.read_parquet("reports/script_family_volume/family_draws.parquet"))
    d=cohort(pd.read_parquet("reports/fantasy_matchup/predictions.parquet"),means,pd.concat(truth,ignore_index=True))
    # Limit coverage denominator to games actually present in archive, but
    # retain every direct-model player on those games (including missing names).
    d=d.loc[d.game_id.isin(paths.game_id)].copy()
    z=fit_calibration(d)
    for name in ("sim_calibrated","blend"):d[name]=z[name].reindex(d.index)
    r=summarize(d)
    # Evaluate raw simulated distribution on analytical truth, not full PPR.
    matches=d.loc[d.covered,KEY+["season","position","partial_actual"]]
    joined=paths.merge(matches,on=KEY,validate="many_to_one")
    loss=[]
    for key,g in joined.groupby(KEY,sort=False):
        y=float(g.partial_actual.iloc[0]);v=g.points.to_numpy(float);w=g.weight.to_numpy(float)
        loss.append(dict(game_id=key[0],team=key[1],actor_id=key[2],season=int(g.season.iloc[0]),position=g.position.iloc[0],crps=crps(v,w,y),within_80=bool(np.interp(.1,np.cumsum(w[np.argsort(v)]),np.sort(v))<=y<=np.interp(.9,np.cumsum(w[np.argsort(v)]),np.sort(v)))))
    q=pd.DataFrame(loss)
    distribution=q.groupby(["season","position"]).agg(n=("crps","size"),crps=("crps","mean"),coverage80=("within_80","mean")).reset_index().to_dict("records")
    d.to_parquet(out/"matched_players.parquet",index=False);q.to_parquet(out/"distribution_scores.parquet",index=False);pd.DataFrame(r).to_csv(out/"comparisons.csv",index=False)
    (out/"report.json").write_text(json.dumps({"results":r,"distribution":distribution,"limitations":["Archived correlated analytical regulation paths, uniform TD allocation, prior historical support. Not newly personnel-aware or red-zone-adjusted. QB/receiver TD counts reconcile only at team level.","Partial score uses receiving/rushing/target-passing yards, receptions, classified pass/run TDs. Omits scrambles, turnovers, two-point plays, unclassified TDs, overtime, laterals and other official scoring adjustments. Same partial truth separately compared with full PPR; missing raw components are not verified inactivity.","Matched direct candidate cohort; missing named players excluded from scoring comparison but coverage reported. Direct benchmark targets official PPR. Calibrated and blended models fit only 2025 held-out forecasts and assessed 2026. No exact live weekly forecast archive or external benchmark; repeated 2026 analysis. Empirical 80% interval approximate and discrete. No production promotion."]},indent=2)+"\n")
    print("JOINT_PPR_RESULTS",json.dumps([v for v in r if v["sample"]=="all_matched"]),flush=True)
    print("JOINT_PPR_DISTRIBUTION",json.dumps(distribution),flush=True)
if __name__=="__main__":main()
