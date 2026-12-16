"""Anchor complete historical paths to a stronger prior-only statistical distribution.
Fit no new event tuples. Retain path weights and compare actual game scripts.
Choose calibration strength on 2025 only; assess 2026.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from long_game_benchmark import KEY,Y,scores,residual_paths
from advanced_game_tournament import cdf_pair,learn_weights
from hybrid_anchor_research import anchor_weights
from hybrid_script_research import VECTOR,observed_scripts,script_metrics,score_vector

def distribution_weights(a,target,q,lam):
    n=len(a)
    F=np.stack([cdf_pair(a[i:i+1],np.ones(1)) for i in range(n)])
    t=cdf_pair(target,q)
    # Minimize squared CDF distance to direct forecast, penalizing departures
    # from uniform raw simulation weights. Convex; all paths unchanged.
    w=learn_weights(F@F.T,F@t,lam*n)
    if not np.isclose(w.sum(),1) or (w<0).any():raise ValueError("Invalid path weights")
    return w

def main():
    out=Path("reports/simulator_distribution_bridge");out.mkdir(parents=True,exist_ok=True)
    src=Path("reports/long_game_benchmark")
    d=pd.read_parquet(src/"panel.parquet")
    p=pd.read_parquet(src/"point_forecasts.parquet")
    champion=pd.read_parquet(src/"distribution_scores.parquet")
    champion=champion.loc[champion.model.eq("prior_oos_champion")].set_index("game_id")
    paths=pd.read_parquet("reports/hybrid_script/path_summaries.parquet")
    truth=[]
    for y in (2025,2026):
        z=pd.read_parquet(f"reports/half_boundary/half_intervals_{y}.parquet")
        s=d.loc[d.season.eq(y)&d.game_id.isin(z.game_id),KEY]
        z=z.loc[z.game_id.isin(s.game_id)]
        truth.append(observed_scripts(z,s))
    truth=pd.concat(truth,ignore_index=True).set_index("game_id")
    rows=[];weights=[]
    for gid,g in paths.groupby("game_id"):
        if gid not in truth.index or gid not in champion.index:continue
        r=truth.loc[gid];year=int(r.season);g=g.sort_values("draw")
        if len(g)!=64 or not np.array_equal(g.draw,np.arange(64)):raise ValueError("Incomplete archived draws")
        a=g[VECTOR].to_numpy(float);s=score_vector(a)
        y=r[VECTOR].to_numpy(float);score=score_vector(y.reshape(1,-1))[0]
        name=champion.loc[gid,"selected_model"]
        z=p.loc[p.model.eq(name)]
        t=z.loc[z.game_id.eq(gid)]
        if len(t)!=1:raise ValueError("Missing direct forecast")
        h=z.loc[z.season.between(year-3,year-1)]
        direct=residual_paths(t[["ph","pa"]].to_numpy(float)[0],h)
        q=np.full(len(direct),1/len(direct))
        variants={"raw":np.full(64,1/64),"original_hybrid":g.hybrid_weight.to_numpy(float),
            "direct_mean_anchor":anchor_weights(s,q@direct),
            "cdf_match_1":distribution_weights(s,direct,q,1.),
            "cdf_match_4":distribution_weights(s,direct,q,4.)}
        rows.append(dict(game_id=gid,season=year,week=int(r.week),model="direct_only",**scores(direct,q,*score)))
        for name,w in variants.items():
            rows.append(dict(game_id=gid,season=year,week=int(r.week),model=name,ess=float(1/(w@w)),**scores(s,w,*score),**script_metrics(a,w,y)))
            weights.append(pd.DataFrame(dict(game_id=gid,season=year,draw=np.arange(64),model=name,weight=w)))
    x=pd.DataFrame(rows)
    # Select only among coherent script models, using previous season.
    tr=x.loc[x.season.eq(2025)&x.model.isin(["original_hybrid","direct_mean_anchor","cdf_match_1","cdf_match_4"])].copy()
    tr["loss"]=tr.margin_crps+tr.total_crps
    selected=tr.groupby("model").loss.mean().idxmin()
    def compare():
        result=[];rng=np.random.default_rng(42)
        for year,g in x.groupby("season"):
            base=g.loc[g.model.eq("original_hybrid")].set_index("game_id")
            for name,z in g.groupby("model"):
                z=z.set_index("game_id");b=base.reindex(z.index)
                if b.margin_crps.isna().any():raise ValueError("Unmatched comparison")
                row=dict(season=int(year),model=name,n=len(z))
                for k in ("margin_crps","total_crps","margin_mae","total_mae","brier","logloss","ess","joint_energy","half_margin_crps","total_snaps_crps"):
                    row[k]=float(z[k].mean()) if z[k].notna().any() else None
                delta=z.margin_crps+z.total_crps-b.margin_crps-b.total_crps
                c=pd.DataFrame(dict(delta=delta,week=z.week)).groupby("week").delta.agg(["sum","count"])
                ix=rng.integers(len(c),size=(1000,len(c)))
                boot=c["sum"].to_numpy()[ix].sum(axis=1)/c["count"].to_numpy()[ix].sum(axis=1)
                row["delta95"]=np.quantile(boot,[.025,.975]).tolist()
                result.append(row)
        return result
    rows=compare()
    x.to_parquet(out/"scores.parquet",index=False);pd.concat(weights,ignore_index=True).to_parquet(out/"weights.parquet",index=False);pd.DataFrame(rows).to_csv(out/"comparisons.csv",index=False)
    (out/"report.json").write_text(json.dumps(dict(results=rows,selected_on_2025=selected,limitations=["Historical 64 path supports; no event editing, OT, player allocations or current-day QB information. CDF matching seeks agreement with stronger direct model, not actual outcome. Direct-only distribution is not a coherent script. Select on 2025 only; repeatedly examined 2026 is exploratory. Re-run 10k historical paths to assess finite-support effects before production."]),indent=2)+"\n")
    print("SIM_BRIDGE_RESULTS",json.dumps(rows),flush=True);print("SIM_BRIDGE_SELECTED",selected,flush=True)
if __name__=="__main__":main()
