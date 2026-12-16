"""Consolidate verified experiment predictions; no new source extraction.

Use identical prediction rows, pregame workload tiers, game-cluster paired
uncertainty and a prior-season-only blend of raw and adjusted ratings.
Research decisions are retrospective and require untouched confirmation.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd

def pivot_checked(x,keys,actual,values):
    if x.duplicated(keys+["variant"]).any():raise ValueError("Duplicate prediction keys")
    if x.groupby(keys,dropna=False)[actual].nunique(dropna=False).gt(1).any().any():raise ValueError("Outcome mismatch")
    p=x.pivot(index=keys,columns="variant",values=values)
    if p.isna().any().any():raise ValueError("Unmatched or nonfinite predictions")
    p.columns=[f"{a}__{b}" for a,b in p.columns]
    return p.reset_index().merge(x[keys+actual].drop_duplicates(),on=keys,validate="one_to_one")

def paired_delta(z,baseline,variant,actual,weights=None):
    v=z.copy()
    w=np.ones(len(v)) if weights is None else v[weights].to_numpy(float)
    v["w"]=w;v["delta"]=w*(v[variant]-v[baseline])
    a=v.groupby("game_id")[["w","delta"]].sum()
    n=a.w.to_numpy();d=a.delta.to_numpy()
    rng=np.random.default_rng(42)
    ix=rng.integers(0,len(a),size=(1000,len(a)))
    boot=d[ix].sum(axis=1)/n[ix].sum(axis=1)
    return {"n":len(v),"games":len(a),"baseline_loss":float(np.average(v[baseline],weights=w)),
        "variant_loss":float(np.average(v[variant],weights=w)),"delta":float(d.sum()/n.sum()),
        "game_bootstrap_95":[float(q) for q in np.quantile(boot,[.025,.975])]}

def player_tiers(x):
    keys=["season","role","game_id","team","actor_id"]
    p=pivot_checked(x,keys,["actual_count","actual_yards"],["pred_count","pred_yards"])
    p=p.loc[p.actor_id.ne("__OTHER__")].copy()
    # Prior-only projected workload, not actual test opportunities.
    c=p["pred_count__recent_per_game"]
    p["tier"]=np.select([p.role.eq("receiver")&c.ge(5),p.role.eq("rusher")&c.ge(10),c.ge(1)],["high","high","regular"],default="low")
    rows=[]
    for (year,role),g in p.groupby(["season","role"]):
        for tier,z in [("all",g)]+list(g.groupby("tier")):
            z=z.copy()
            for metric in ("yards","count"):
                for variant in ("recent_per_game","factor_units","factor_player"):
                    z["loss_"+variant]=(z[f"pred_{metric}__{variant}"]-z["actual_"+metric]).abs()
                for base,var in (("recent_per_game","factor_units"),("recent_per_game","factor_player"),("factor_units","factor_player")):
                    r=paired_delta(z,"loss_"+base,"loss_"+var,"actual_"+metric)
                    rows.append({"season":int(year),"role":role,"tier":tier,"metric":metric,"baseline":base,"variant":var,**r})
    return rows

def fit_weight(history):
    # Closed-form constrained weighted least squares on earlier seasons'
    # out-of-sample predictions. No current-year outcomes.
    a=history["pred__adjusted_additive"]-history["pred__raw_shrunk_additive"]
    b=history.actual-history["pred__raw_shrunk_additive"]
    w=history.denominator
    den=float((w*a*a).sum())
    return float(np.clip((w*a*b).sum()/den,0,1)) if den>0 else 0.

def rating_blend(x):
    keys=["season","week","game_id","team","metric","split"]
    x=x.loc[x.variant.isin(["raw_shrunk_additive","adjusted_additive"])]
    p=pivot_checked(x,keys,["actual","denominator"],["pred"])
    rows=[]
    for (metric,split),g in p.groupby(["metric","split"]):
        for year in sorted(g.season.unique()):
            h=g.loc[g.season.lt(year)];z=g.loc[g.season.eq(year)].copy()
            if h.season.nunique()<1:continue
            weight=fit_weight(h)
            raw=z["pred__raw_shrunk_additive"];adj=z["pred__adjusted_additive"]
            z["raw"]=(raw-z.actual)**2
            z["adjusted"]=(adj-z.actual)**2
            z["blend"]=(raw+weight*(adj-raw)-z.actual)**2
            r=paired_delta(z,"raw","blend","actual",weights="denominator")
            rows.append({"season":int(year),"metric":metric,"split":split,"weight_adjusted":weight,
                "training_seasons":sorted(int(v) for v in h.season.unique()),
                "full_adjusted_loss":float(np.average(z.adjusted,weights=z.denominator)),**r})
    return rows

def main():
    a=argparse.ArgumentParser();a.add_argument("--player",default="reports/pregame_player/paired_predictions.parquet");a.add_argument("--ratings",default="reports/adjusted_validation/paired_predictions.parquet");a.add_argument("--output-dir",default="reports/consolidated_validation");a=a.parse_args()
    out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True)
    p=player_tiers(pd.read_parquet(a.player));r=rating_blend(pd.read_parquet(a.ratings))
    pd.DataFrame(p).to_csv(out/"player_tiers.csv",index=False);pd.DataFrame(r).to_csv(out/"rating_blends.csv",index=False)
    (out/"report.json").write_text(json.dumps({"source_runs":[49076427459,49076594492],"player_tiers":p,"rating_blends":r,"limitations":["Player high workload is defined from prior per-game opportunity predictions (receivers >=5, rushers >=10); actual zero-usage candidates retained. OTHER excluded from named-player comparisons.","Analytical yards and opportunities are not official box-score projections. No active roster or injury integration.","Blend weight estimated using earlier annual out-of-sample predictions only, bounded 0–1. Retrospective exploration, not independent future validation.","Game-cluster bootstrap does not account for serial dependence or repeated model selection. No production promotion."]},indent=2)+"\n")
    print("HIGH_WORKLOAD_RESULTS",json.dumps([z for z in p if z["season"]>=2025 and z["tier"]=="high" and z["metric"]=="yards" and z["variant"]=="factor_player"]),flush=True)
    print("RATING_BLEND_RESULTS",json.dumps([z for z in r if z["season"]>=2025]),flush=True)
if __name__=="__main__":main()
