"""Conditional roster exclusion sensitivity, NOT verified injury forecasts.

Reuse exact live point model rates and team anchors; test the historical
OUT-only proportional redistribution rule under an explicit hypothetical
exclusion list. No modification of baseline scores or distributions.
"""
from pathlib import Path
import json,hashlib,unittest
import numpy as np
import pandas as pd
from availability_audit import forecast
from ppr_research import RATE,TD
from live_player_exact import KEY,GROUP

PARENT={"passing_tds":"attempts","rushing_tds":"carries","receiving_tds":"targets"}

def assumptions(review):
    result=[]
    for r in review:
        # No absence-based exclusions. Reserve/developmental roster codes
        # and single explicit Out report are evidence for scenario only.
        status={v.upper() for v in r["roster_status"]}
        injury={v.upper() for v in r["injury_status"]}
        if "CONFLICTING_SOURCE_VALUES" in r["flags"] or r["other_teams"]:continue
        reason=[]
        if status and status<={"RES","DEV"}:reason.append("Assume reserve/developmental player unavailable")
        if injury=={"OUT"}:reason.append("Assume observed Out report still valid")
        if reason:result.append({k:r[k] for k in KEY}|dict(name=r["name"],reason=reason))
    return result

def conditional(u,e,t,b,excluded):
    ids=set(tuple(r[k] for k in KEY) for r in excluded)
    if u.duplicated(KEY+["metric"]).any() or t.duplicated(KEY+["metric"]).any():raise ValueError("Duplicate input key")
    x=u.copy()
    x["pregame_status"]=["OUT" if k in ids else "UNKNOWN" for k in x[KEY].itertuples(index=False,name=None)]
    x=forecast(x)
    x["pred_new"]=x.redistribute*x.team_total_pred
    np.testing.assert_allclose(x.groupby(GROUP).pred_new.sum(),u.groupby(GROUP).pred.sum(),atol=1e-8)
    if x.loc[x.out_flag,"pred_new"].abs().sum()>1e-9:raise ValueError("Excluded player usage")
    # Efficiency rates are unchanged; scale opportunities only.
    ep=[]
    for name,(market,_,weight) in RATE.items():
        a=e.loc[e.metric.eq(name),KEY+["rate"]].merge(x.loc[x.metric.eq(market),KEY+["pred_new"]],on=KEY,validate="one_to_one")
        if len(a)!=len(e.loc[e.metric.eq(name)]):raise ValueError("Missing efficiency opportunity")
        a[name]=a.rate*a.pred_new*weight
        ep.append(a[KEY+[name]])
    # The selected TD forecast is proportional to predicted usage times
    # historical rate. Multiplying by the opportunity ratio and rescaling
    # preserves that exact formula when there is positive remaining mass.
    tp=[];group=["game_id","team"]
    for metric,market in PARENT.items():
        a=t.loc[t.metric.eq(metric)].merge(x.loc[x.metric.eq(market),KEY+["pred","pred_new","redistribute","out_flag"]],on=KEY,validate="one_to_one",suffixes=("","_scenario"))
        if len(a)!=len(t.loc[t.metric.eq(metric)]):raise ValueError("Missing TD opportunity")
        anchor=a.groupby(group).expected_td.transform("sum")
        ratio=np.divide(a.pred_new,a.pred,out=np.zeros(len(a)),where=a.pred.to_numpy()>0)
        a["raw"]=a.expected_td*ratio
        mass=a.groupby(group).raw.transform("sum")
        a["scenario_td"]=np.where(mass>1e-8,a.raw/np.maximum(mass,1e-8),a.redistribute)*anchor
        np.testing.assert_allclose(a.groupby(group).scenario_td.sum(),a.groupby(group).expected_td.sum(),atol=1e-8)
        if a.loc[a.out_flag_scenario,"scenario_td"].abs().sum()>1e-9:raise ValueError("Excluded player TD")
        tp.append(a[KEY+["metric","unseen","scenario_td"]])
    td=pd.concat(tp,ignore_index=True)
    pivot=td.groupby(group+["metric"]).scenario_td.sum().unstack()
    np.testing.assert_allclose(pivot.passing_tds,pivot.receiving_tds,atol=1e-8)
    z=b[KEY+["prior_pos","component","residual_est","last6"]].copy()
    for a in ep:z=z.merge(a,on=KEY,how="left",validate="one_to_one")
    for metric,w in TD.items():
        a=td.loc[td.metric.eq(metric)&td.unseen.eq(0),KEY+["scenario_td"]].rename(columns={"scenario_td":metric})
        a[metric]*=w;z=z.merge(a,on=KEY,how="left",validate="one_to_one")
    z["excluded_assumption"]=[k in ids for k in z[KEY].itertuples(index=False,name=None)]
    z["scenario_ppr"]=np.where(z.excluded_assumption,0.,z[list(RATE)+list(TD)].fillna(0).sum(axis=1)+z.residual_est)
    z["delta"]=z.scenario_ppr-z.component
    if not np.isfinite(z[["component","scenario_ppr","delta"]]).all().all():raise ValueError("Nonfinite forecast")
    return x,td,z

class Tests(unittest.TestCase):
    def test_assumptions(self):
        base=dict(game_id="g",team="T",player_id="P",name="P",flags=[],other_teams=[],injury_status=[])
        self.assertEqual(len(assumptions([base|dict(roster_status=["RES"])])),1)
        self.assertEqual(len(assumptions([base|dict(roster_status=[])])),0)
        self.assertEqual(len(assumptions([base|dict(roster_status=["RES","ACT"])])),0)
    def test_group(self):
        a=pd.DataFrame(dict(game_id=["g"]*3,team=["T"]*3,metric=["targets"]*3,share=[.4,.5,.1],unseen=[0,0,1],pregame_status=["OUT","UNKNOWN","UNKNOWN"]))
        np.testing.assert_allclose(forecast(a).redistribute,[0,5/6,1/6])

def main():
    root=Path("reports");out=root/"roster_sensitivity";out.mkdir(parents=True,exist_ok=True)
    exact=root/"live_player_exact";rev=root/"live_availability_review";payload=root/"prime_live_payload"
    paths=[exact/"usage.parquet",exact/"efficiency.parquet",exact/"touchdowns.parquet",exact/"ppr_points.parquet",rev/"candidate_review.json",rev/"report.json",payload/"manifest.json"]
    u,e,t,b=[pd.read_parquet(p) for p in paths[:4]]
    review,r,m=[json.loads(p.read_text()) for p in paths[4:]]
    if (r["season"],r["week"])!=(m["season"],m["week"]):raise ValueError("Mixed vintage")
    if set(tuple(v[k] for k in KEY) for v in review)!=set(b[KEY].itertuples(index=False,name=None)):raise ValueError("Review coverage")
    now=pd.Timestamp.now(tz="UTC")
    if any(pd.Timestamp(g["kickoff"])<=now for g in m["matchups"]):raise ValueError("Slate expired")
    # No-op reconstruction must exactly reproduce frozen point model.
    _,_,base=conditional(u,e,t,b,[])
    np.testing.assert_allclose(base.scenario_ppr,base.component,atol=1e-8,rtol=1e-8)
    excluded=assumptions(review)
    x,td,z=conditional(u,e,t,b,excluded)
    z=z.merge(pd.DataFrame(review)[KEY+["name"]],on=KEY,validate="one_to_one")
    z["scenario_only"]=True
    z.to_parquet(out/"conditional_ppr.parquet",index=False);x.to_parquet(out/"conditional_usage.parquet",index=False);td.to_parquet(out/"conditional_td.parquet",index=False)
    (out/"assumptions.json").write_text(json.dumps(excluded,indent=2)+"\n")
    top=z.loc[~z.excluded_assumption].sort_values("delta",ascending=False).head(15)[KEY+["name","component","scenario_ppr","delta"]]
    report=dict(mode="hypothetical_roster_exclusion",publication_allowed=False,season=m["season"],week=m["week"],generated_at=now.isoformat(),
       candidates=len(z),assumed_unavailable=len(excluded),affected_games=int(z.loc[z.delta.abs()>1e-8,"game_id"].nunique()),
       changed_players=int(z.delta.abs().gt(1e-8).sum()),max_noop_error=float(base.delta.abs().max()),
       largest_increases=json.loads(top.to_json(orient="records")),
       source_runs={"points":50117929007,"review":50127351882,"payload":50121825588},
       sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
       limitations=["Hypothetical exclusions only, not certified inactive status. No automatic baseline edits.",
       "Conserve attempts, carries, targets and paired passing/receiving TD expectations. Retain unknown bucket; do not invent missing candidates.",
       "Point projections only; no adjusted probability ranges, correlated scenarios or team score change. Do not combine baseline distribution with conditional mean.",
       "Prospective effectiveness not yet measured. Production publication disabled."])
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("ROSTER_SENSITIVITY",json.dumps({k:v for k,v in report.items() if k not in ("sha256","limitations")}),flush=True)

if __name__=="__main__":
    import sys
    if "--self-test" in sys.argv:unittest.main(argv=[sys.argv[0]])
    else:main()
