"""Attribute regulation scoring bias to observed-state expectations vs rollout.

This is a conditional diagnostic using actual start states, NOT a pregame
forecast. Exact expectations reproduce the discrete prototype donor mixtures
without Monte Carlo noise. Missing/quarantined intervals are not imputed.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from regulation_prototype import Sampler,binned,prior
from matchup_joint_research import prepare
from nfl_edge import configure_cache,normalize_schedule
from schedule_loader import load_nflverse_schedules

class Means:
    def __init__(self,sampler):
        self.s=sampler;self.cache={}
    def pool_mean(self,p,clock):
        if p is None:return None,0
        k=int(np.searchsorted(p.duration,clock,side="right"))
        n=len(p.term)+k
        if not n:return None,0
        key=id(p)
        if key not in self.cache:
            v=self.s.v
            self.cache[key]=(v[p.term].sum(axis=0),np.vstack([np.zeros((1,v.shape[1])),np.cumsum(v[p.cont],axis=0)]))
        term,cont=self.cache[key]
        a=(term+cont[k]).copy()
        a[2]+=clock*len(p.term)-term[2]
        return a/n,n
    def expected(self,r,units):
        s=self.s;clock=r.start_clock
        cb,fb,lb=map(int,binned(clock,r.start_field,r.start_lead))
        p=s.get(["cb"],[cb])
        a,n=self.pool_mean(p,clock)
        if not n:a,n=self.pool_mean(s.all,clock)
        if not n:raise ValueError("No feasible donor")
        for keys,vals,strength in ((["cb","fb"],[cb,fb],100),(["cb","fb","lb"],[cb,fb,lb],80),(["cb","fb","lb","half"],[cb,fb,lb,r.half],80)):
            q,k=self.pool_mean(s.get(keys,vals),clock)
            if k:
                w=k/(k+strength);a=(1-w)*a+w*q
        if units:
            for side,team in (("start_team",r.start_team),("opponent_team",r.opponent_team)):
                q,k=self.pool_mean(s.get(["cb","fb",side],[cb,fb,team]),clock)
                if not k:q,k=self.pool_mean(s.get(["cb",side],[cb,team]),clock)
                if k:
                    w=.25*k/(k+40);a=(1-w)*a+w*q
        return a

def evaluate(x):
    rows=[]
    for (year,week),test in x.loc[x.season.ge(2025)].groupby(["season","week"]):
        h=prior(x,year,week,test.gameday.min())
        if len(h)<1000:continue
        means=Means(Sampler(h))
        for r in test.itertuples(index=False):
            actual=r.points_for+r.points_against
            for name,u in (("context",False),("context_units",True)):
                a=means.expected(r,u)
                rows.append({"season":int(year),"week":int(week),"game_id":r.game_id,"half":r.half,"start_play_id":r.start_play_id,
                    "variant":name,"field_bucket":str(r.field_bucket),"clock_bucket":str(r.fine_clock),"actual_terminal":r.terminal,
                    "pred_points":float(a[0]+a[1]),"actual_points":float(actual),"pred_off_points":float(a[0]),"actual_off_points":float(r.points_for),
                    "pred_terminal":float(a[3]),"pred_elapsed":float(a[2]),"actual_elapsed":float(r.elapsed),"pred_snaps":float(a[6]),"actual_snaps":float(r.snaps)})
    return pd.DataFrame(rows)
def summarize(x,truth,sim):
    r=[]
    game=x.groupby(["season","variant","game_id"]).agg(expected=("pred_points","sum"),observed=("actual_points","sum"),intervals=("actual_points","size")).reset_index()
    g=game.merge(truth[["game_id","actual_total"]].drop_duplicates(),on="game_id",validate="many_to_one")
    g=g.merge(sim[["game_id","variant","pred_total"]],on=["game_id","variant"],validate="one_to_one")
    # Use observed excluded intervals and opening points ONLY to construct
    # a matched diagnostic. Never use this as a deployable forecast.
    g["conditional_total_with_actual_excluded"]=g.expected+(g.actual_total-g.observed)
    g["one_step_bias"]=g.expected-g.observed
    g["rollout_bias"]=g.pred_total-g.actual_total
    g["rollout_minus_conditional"]=g.pred_total-g.conditional_total_with_actual_excluded
    for (year,name),v in g.groupby(["season","variant"]):
        r.append({"season":int(year),"variant":name,"games":len(v),"matched_intervals":int(v.intervals.sum()),
            "actual_total":float(v.actual_total.mean()),"pred_total":float(v.pred_total.mean()),
            "observed_state_total_diagnostic":float(v.conditional_total_with_actual_excluded.mean()),
            "one_step_bias":float(v.one_step_bias.mean()),"rollout_bias":float(v.rollout_bias.mean()),
            "rollout_minus_conditional":float(v.rollout_minus_conditional.mean())})
    return r,g
def main():
    p=argparse.ArgumentParser();p.add_argument("--end",type=int,required=True);p.add_argument("--input",default="reports/half_boundary");p.add_argument("--simulation",default="reports/regulation_prototype/game_predictions.csv");p.add_argument("--output-dir",default="reports/scoring_bias");a=p.parse_args()
    configure_cache(Path(".nfl_cache"));out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True)
    frames=[]
    for year in range(2020,a.end+1):
        s=normalize_schedule(load_nflverse_schedules([year]).to_pandas())
        s=s.loc[s.game_type.eq("REG")&s.home_score.notna()&s.away_score.notna()]
        frames.append(prepare(pd.read_parquet(Path(a.input)/f"half_intervals_{year}.parquet"),s))
    x=evaluate(pd.concat(frames,ignore_index=True))
    sim=pd.read_csv(a.simulation);r,g=summarize(x,sim,sim)
    x.to_parquet(out/"observed_state_expectations.parquet",index=False);g.to_csv(out/"game_bias.csv",index=False)
    bucket=x.groupby(["season","variant","field_bucket","clock_bucket"]).agg(n=("actual_points","size"),actual=("actual_points","mean"),expected=("pred_points","mean"),terminal_actual=("actual_terminal","mean"),terminal_pred=("pred_terminal","mean")).reset_index()
    bucket.to_csv(out/"state_bias.csv",index=False)
    (out/"report.json").write_text(json.dumps({"results":r,"limitations":["Actual start states and actual excluded/opening points used only in diagnostic, not pregame predictions. One-step bias plus rollout-minus-conditional equals total rollout bias by construction; latter includes state propagation, opening sampling, excluded intervals and Monte Carlo noise, not a causal decomposition.","Exact expectation matches discrete prototype mixture, no current-state target outcome used in weighting. Earlier dates and weeks only. No production promotion."]},indent=2)+"\n")
    print("SCORING_BIAS_RESULTS",json.dumps(r),flush=True)
if __name__=="__main__":main()
