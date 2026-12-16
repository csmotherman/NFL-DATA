"""Audit Week 4–13 PPR accuracy on frozen and expanding weekly fits.

Frozen annual predictions reproduce the archived backtest; expanding weekly
refits match the Week 14 recipe, with only earlier weeks in training.
Model family choices were selected retrospectively, not prospectively.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from fantasy_matchup_research import predict,HIST,OWN

CHOSEN={"QB":"adjusted_dvp","RB":"player","WR":"raw_dvp","TE":"usage"}
def weekly(x):
    usage=[k for k in HIST if k.startswith(("targets_","carries_","attempts_"))]
    env=["home"]+HIST+OWN
    models={"QB":env+["adjusted_dvp"],"RB":HIST,"WR":env+["raw_dvp"],"TE":usage}
    rows=[]
    for pos,g in x.groupby("position"):
        for week in range(4,14):
            tr=g.loc[g.season.lt(2026)|(g.season.eq(2026)&g.week.lt(week))]
            te=g.loc[g.season.eq(2026)&g.week.eq(week)].copy()
            if te.empty:continue
            te["pred"]=predict(tr,te,models[pos])
            te["recent3"]=te.fantasy_points_ppr_3
            te["variant"]="weekly_refit"
            rows.append(te[["game_id","team","player_id","position","season","week","actual","recorded","pred","recent3","variant"]])
    return pd.concat(rows,ignore_index=True)
def metrics(g):
    e=g.pred-g.actual;a=abs(e)
    # Spearman computed separately by week; pooled correlation is not lineup skill.
    corrs=[]
    for _,v in g.groupby("week"):
        if len(v)>2 and v.pred.nunique()>1 and v.actual.nunique()>1:
            corrs.append(v.pred.rank().corr(v.actual.rank()))
    return dict(n=len(g),actual_mean=float(g.actual.mean()),pred_mean=float(g.pred.mean()),mae=float(a.mean()),rmse=float(np.sqrt(np.square(e).mean())),bias=float(e.mean()),median_ae=float(a.median()),within3=float(a.le(3).mean()),within5=float(a.le(5).mean()),within10=float(a.le(10).mean()),spearman=float(np.mean(corrs)) if corrs else None,recorded_rate=float(g.recorded.mean()),recent3_mae=float(abs(g.recent3-g.actual).mean()))
def main():
    out=Path("reports/ppr_accuracy");out.mkdir(parents=True,exist_ok=True)
    x=pd.read_parquet("reports/fantasy_matchup/panel.parquet")
    v=weekly(x)
    p=pd.read_parquet("reports/fantasy_matchup/predictions.parquet")
    p=p.loc[p.season.eq(2026)&p.week.between(4,13)&p.variant.eq(p.position.map(CHOSEN))].copy()
    k=["game_id","team","player_id","position","season","week"]
    p=p.merge(v[k+["recent3"]],on=k,validate="one_to_one")
    p["variant"]="annual_frozen"
    if set(map(tuple,v[k].to_numpy()))!=set(map(tuple,p[k].to_numpy())):raise ValueError("Unmatched forecast cohort")
    z=pd.concat([v,p[v.columns]],ignore_index=True)
    rows=[]
    for (pos,variant),g in z.groupby(["position","variant"]):
        for start in (4,5):
            h=g.loc[g.week.ge(start)]
            for label,a in (("all",h),("recorded",h.loc[h.recorded])):
                rows.append(dict(position=pos,variant=variant,start=start,end=13,cohort=label,**metrics(a)))
    weeks=[dict(position=pos,variant=variant,week=int(w),**metrics(g)) for (pos,variant,w),g in z.groupby(["position","variant","week"])]
    z.to_parquet(out/"predictions.parquet",index=False)
    pd.DataFrame(rows).to_csv(out/"summary.csv",index=False);pd.DataFrame(weeks).to_csv(out/"weekly.csv",index=False)
    print("PPR_ACCURACY",json.dumps(rows),flush=True);print("PPR_WEEKLY",json.dumps(weeks),flush=True)
if __name__=="__main__":main()
