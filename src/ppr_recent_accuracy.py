"""Audit the exact Week 14 selected model families on 2026 OOS weeks 4–13.
Annual frozen fits, not live weekly refits; model selection retrospective.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
MODELS={"QB":"adjusted_dvp","RB":"player","WR":"raw_dvp","TE":"usage"}
def main():
    x=pd.read_parquet("reports/fantasy_matchup/predictions.parquet")
    x=x.loc[x.season.eq(2026)&x.week.between(4,13)].copy()
    x=x.loc[x.variant.eq(x.position.map(MODELS))]
    if x.duplicated(["game_id","team","player_id"]).any():raise ValueError("Duplicate selected predictions")
    x["error"]=x.pred-x.actual
    x["abs_error"]=abs(x.error)
    def stats(g):
        a=g.actual.to_numpy(float);p=g.pred.to_numpy(float);e=p-a
        return dict(n=len(g),actual=float(a.mean()),pred=float(p.mean()),mae=float(abs(e).mean()),rmse=float(np.sqrt((e*e).mean())),bias=float(e.mean()),median_ae=float(np.median(abs(e))),within3=float((abs(e)<=3).mean()),within5=float((abs(e)<=5).mean()),within10=float((abs(e)<=10).mean()),corr=float(np.corrcoef(a,p)[0,1]) if len(g)>1 and np.std(a)>0 and np.std(p)>0 else None,recorded_rate=float(g.recorded.mean()))
    rows=[];weekly=[];bins=[]
    for start in (4,5):
        for pos,g in x.loc[x.week.ge(start)].groupby("position"):
            rows.append(dict(start=start,position=pos,group="all",**stats(g)))
            a=g.loc[g.recorded]
            if len(a):rows.append(dict(start=start,position=pos,group="recorded_only",**stats(a)))
    for (pos,week),g in x.groupby(["position","week"]):weekly.append(dict(position=pos,week=int(week),**stats(g)))
    for (pos,group),g in x.loc[x.week.ge(5)].assign(band=lambda q:pd.cut(q.pred,[-np.inf,5,10,15,20,np.inf],right=False)).groupby(["position","band"],observed=True):
        bins.append(dict(position=pos,band=str(group),**stats(g)))
    out=Path("reports/ppr_accuracy");out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(out/"summary.csv",index=False);pd.DataFrame(weekly).to_csv(out/"weekly.csv",index=False);pd.DataFrame(bins).to_csv(out/"calibration.csv",index=False)
    print("PPR_ACCURACY",json.dumps(rows),flush=True)
    print("PPR_WEEKLY",json.dumps(weekly),flush=True)
    print("PPR_BINS",json.dumps(bins),flush=True)
if __name__=="__main__":main()
