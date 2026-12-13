"""Drive-start conditional research, not a pregame simulator.

Use the audited drive candidates and preserve full candidate sequence before
quarantine. All outcome probabilities are estimated on earlier seasons only.
No terminal drive metadata is used as a predictor.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import nflreadpy as nfl
from nfl_edge import configure_cache,normalize_schedule
from schedule_loader import load_nflverse_schedules
from data_contract import normalize_teams
from data_join_audit import play_masks
from football_drive_audit import audit_drives,COLS

OUTCOMES=("Punt","Touchdown","Field goal","Turnover","End of half","Turnover on downs","Missed field goal","Opp touchdown","Safety")
KEYS=["game_id","fixed_drive"]

def prepare(raw,schedule):
    d,score,audit=audit_drives(raw,schedule)
    if not score.reconciled.all():
        raise ValueError("Unreconciled scoring events; refuse drive research")
    p=raw.loc[raw.season_type.eq("REG")&raw.game_id.isin(schedule.game_id)].copy()
    m=play_masks(p)
    legal=m["scrimmage"]|p.play_type.isin(["punt","field_goal","qb_kneel","qb_spike"])
    starts=p.loc[legal&p.fixed_drive.notna()&p.posteam.notna()].sort_values(["game_id","play_id"]).groupby(KEYS,sort=False).head(1)
    starts=starts[KEYS+["play_id","posteam","defteam","qtr","game_seconds_remaining","yardline_100","posteam_score","defteam_score"]].rename(columns={"posteam":"start_team","defteam":"start_opponent","play_id":"start_play_id","qtr":"start_qtr","game_seconds_remaining":"start_clock","yardline_100":"start_field"})
    x=d.merge(starts,on=KEYS,validate="one_to_one").sort_values(["game_id","start_play_id"]).reset_index(drop=True)
    if len(x)!=len(d):raise ValueError("Drive start coverage mismatch")
    x=x.rename(columns={"start_team":"home_team","start_opponent":"away_team"})
    x=normalize_teams(x).rename(columns={"home_team":"start_team","away_team":"start_opponent"})
    x["start_lead"]=x.posteam_score-x.defteam_score
    x["half"]=np.where(x.start_qtr.le(2),1,np.where(x.start_qtr.le(4),2,3))
    x["field_bucket"]=pd.cut(x.start_field,bins=[0,20,40,60,80,100],labels=["1-20","21-40","41-60","61-80","81-100"],include_lowest=False)
    x["lead_bucket"]=pd.cut(x.start_lead,bins=[-np.inf,-8,-1,7,np.inf],labels=["trailing_8plus","trailing_1_7","tied_or_leading_7","leading_8plus"])
    x["half_clock"]=x.start_clock-np.where(x.half.eq(1),1800,0)
    x["clock_bucket"]=pd.cut(x.half_clock,bins=[-1,120,300,900,1800],labels=["0-120","121-300","301-900","901-1800"])
    x["valid_start"]=x.start_field.between(1,100)&x.start_clock.between(0,3600)&x.start_qtr.between(1,4)&x.start_lead.notna()&x.clock_bucket.notna()&x.start_team.eq(x.team)&x.start_opponent.eq(x.opponent_team)
    x["research_eligible"]=x.eligible_drive&x.valid_start&x.fixed_drive_result.isin(OUTCOMES)
    # Shift BEFORE excluding bad drives. Never bridge an ambiguous possession,
    # a halftime, or overtime. These are observed subsequent start states.
    g=x.groupby("game_id",sort=False)
    for c in ["research_eligible","start_team","half","start_field","start_clock","start_play_id"]:
        x["next_"+c]=g[c].shift(-1)
    x["elapsed_to_next"]=x.start_clock-x.next_start_clock
    x["transition_eligible"]=x.research_eligible&x.next_research_eligible.eq(True)&x.half.eq(x.next_half)&x.elapsed_to_next.between(0,1800)&x.fixed_drive_result.ne("End of half")
    x["same_offense_next"]=x.start_team.eq(x.next_start_team).where(x.transition_eligible)
    # Report duration as source metadata, not elapsed between possessions.
    x["valid_top"]=x.reported_top_seconds.where(x.reported_top_seconds.between(0,1800)&x.research_eligible)
    audit["research_eligible"]=int(x.research_eligible.sum())
    audit["regulation_transitions"]=int(x.transition_eligible.sum())
    audit["unknown_outcome_labels"]=sorted(set(x.fixed_drive_result.dropna())-set(OUTCOMES))
    return x,audit

def distributions(x,groups):
    a=x.loc[x.research_eligible].copy()
    a["outcome"]=a.fixed_drive_result
    counts=a.groupby(groups+["outcome"],observed=True).size().rename("count").reset_index()
    counts["n"]=counts.groupby(groups,observed=True)["count"].transform("sum")
    counts["probability"]=counts["count"]/counts["n"]
    return counts

def fit_probs(train,test,variant):
    """Hierarchical empirical probabilities. Positive pseudocounts preserve
    probability mass for rare outcomes; no actual test outcomes in fitting."""
    outcomes=list(OUTCOMES);k=len(outcomes)
    base=train.fixed_drive_result.value_counts().reindex(outcomes,fill_value=0).to_numpy(float)
    prior=(base+1)/(base.sum()+k)
    pred=np.tile(prior,(len(test),1))
    def update(keys,strength):
        nonlocal pred
        h=train.groupby(keys+["fixed_drive_result"],observed=True).size().unstack(fill_value=0).reindex(columns=outcomes,fill_value=0).reset_index()
        z=test[keys].merge(h,on=keys,how="left",validate="many_to_one",sort=False)
        counts=z[outcomes].fillna(0).to_numpy(float)
        pred=(counts+strength*pred)/(counts.sum(axis=1,keepdims=True)+strength)
    if variant!="league":
        update(["field_bucket"],100.)
        update(["field_bucket","lead_bucket","clock_bucket"],80.)
    if variant=="context_team_opponent":
        # Blend separately smoothed team and opponent deviations from context.
        context=pred.copy()
        update(["team","field_bucket"],100.)
        off=pred.copy();pred=context.copy()
        update(["opponent_team","field_bucket"],100.)
        pred=(off+pred)/2
    if not np.allclose(pred.sum(axis=1),1) or (pred<=0).any():raise ValueError("Invalid probability vector")
    return pred

def evaluate(x):
    rows=[]
    x=x.loc[x.research_eligible].copy()
    for year in sorted(x.season.unique()):
        if year<2017:continue
        tr=x.loc[x.season.between(year-3,year-1)]
        te=x.loc[x.season.eq(year)]
        if len(tr)<1000 or te.empty:continue
        y=pd.Categorical(te.fixed_drive_result,categories=OUTCOMES).codes
        actual=np.eye(len(OUTCOMES))[y]
        for variant in ("league","context","context_team_opponent"):
            p=fit_probs(tr,te,variant)
            rows.append({"season":int(year),"variant":variant,"drives":len(te),"train_drives":len(tr),"log_loss":float(-np.log(p[np.arange(len(te)),y]).mean()),
                         "multiclass_brier":float(np.square(p-actual).sum(axis=1).mean()),"accuracy":float((p.argmax(axis=1)==y).mean())})
    return pd.DataFrame(rows)

def main():
    a=argparse.ArgumentParser();a.add_argument("--start",type=int,default=2014);a.add_argument("--end",type=int,required=True);a.add_argument("--output-dir",default="reports/drive_outcome_research");a=a.parse_args()
    out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True);configure_cache(Path(".nfl_cache"))
    frames=[];audits=[]
    for year in range(a.start,a.end+1):
        s=normalize_schedule(load_nflverse_schedules([year]).to_pandas())
        s=s.loc[s.game_type.eq("REG")&s.home_score.notna()&s.away_score.notna()]
        raw=nfl.load_pbp([year]).select(COLS).to_pandas()
        x,r=prepare(raw,s);r["season"]=year
        x.to_parquet(out/f"drive_states_{year}.parquet",index=False)
        frames.append(x);audits.append(r)
        print("DRIVE_STATE_AUDIT",json.dumps({"season":year,"candidates":len(x),"eligible":r["research_eligible"],"transitions":r["regulation_transitions"],"unknown_outcomes":r["unknown_outcome_labels"]}),flush=True)
    x=pd.concat(frames,ignore_index=True)
    profiles=distributions(x,["season","field_bucket","lead_bucket","clock_bucket"])
    profiles.to_csv(out/"context_outcomes.csv",index=False)
    distributions(x,["season","team","field_bucket"]).to_csv(out/"offense_outcomes.csv",index=False)
    distributions(x,["season","opponent_team","field_bucket"]).to_csv(out/"defense_outcomes.csv",index=False)
    tr=x.loc[x.transition_eligible]
    transition=tr.groupby(["season","fixed_drive_result"],observed=True).agg(n=("game_id","size"),next_field_mean=("next_start_field","mean"),same_offense_rate=("same_offense_next","mean"),elapsed_mean=("elapsed_to_next","mean")).reset_index()
    transition.to_csv(out/"observed_transitions.csv",index=False)
    r=evaluate(x);r.to_csv(out/"conditional_outcome_backtest.csv",index=False)
    print("DRIVE_BACKTEST",r.to_json(orient="records"),flush=True)
    print("DRIVE_FIELD_2026",distributions(x.loc[x.season.eq(a.end)],["field_bucket"]).to_json(orient="records"),flush=True)
    (out/"method.json").write_text(json.dumps({"status":"conditional_research_only","audits":audits,"outcomes":OUTCOMES,
       "limitations":["Observed field position, score, clock are known at drive start, not before the game.","Outcome labels are source categories; scoring-event totals independently reconciled within the source ecosystem.","No transition across halftime, overtime, or quarantined neighboring drives.","Fixed smoothing strengths are diagnostic choices; no current-season adaptation in annual folds.","Team/opponent profiles are descriptive, not causal or opponent-strength-adjusted.","No simulation, no production model or betting use."]},indent=2)+"\n")
if __name__=="__main__":main()
