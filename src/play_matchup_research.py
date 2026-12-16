"""Matched chronological play-selection and execution research.

Actual current game situation is a conditional input. Observed play family,
target, and FTN blitz are allowed only in conditional execution experiments,
not in the pre-play selection prediction. No production or simulator.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import nflreadpy as nfl
from data_contract import normalize_teams
from data_join_audit import play_masks
from nfl_edge import configure_cache,normalize_schedule
from schedule_loader import load_nflverse_schedules

COLS="""game_id play_id season week season_type posteam defteam play_type qb_kneel qb_spike two_point_attempt extra_point_attempt qb_dropback qb_scramble pass_attempt sack receiver_player_id complete_pass field_goal_attempt down ydstogo yardline_100 score_differential half_seconds_remaining qtr air_yards pass_location run_location epa yards_gained qb_hit interception fumble_lost""".split()
STATE=["down_group","distance_group","field_group","score_group","clock_group"]
UNIT_STATE=["down_group","distance_group"]
FAMILIES=["dropback","designed_run"]
# All cutoffs and shrinkage strengths are fixed research choices.
def prepare(raw,schedule):
    p=raw.loc[raw.season_type.eq("REG")&raw.game_id.isin(schedule.game_id)].copy()
    m=play_masks(p)
    p["family"]=np.where(m["dropback"],"dropback","designed_run")
    p["target_observed"]=m["target"]
    p=p.loc[m["scrimmage"]&p.qtr.between(1,4)].copy()
    p=normalize_teams(p.rename(columns={"posteam":"team","defteam":"opponent_team"}))
    p=p.merge(schedule[["game_id","gameday"]],on="game_id",validate="many_to_one")
    p["gameday"]=pd.to_datetime(p.gameday)
    valid=p.down.between(1,4)&p.ydstogo.gt(0)&p.yardline_100.between(1,100)&p.score_differential.notna()&p.half_seconds_remaining.between(0,1800)&p.team.notna()&p.opponent_team.notna()
    p=p.loc[valid].copy()
    p["down_group"]=p.down.astype(int).astype(str)
    p["distance_group"]=pd.cut(p.ydstogo,[0,3,6,10,np.inf],labels=["short","medium","normal","long"]).astype(str)
    p["field_group"]=pd.cut(p.yardline_100,[0,20,50,80,100],labels=["red_zone","opp_half","own_mid","backed_up"]).astype(str)
    p["score_group"]=pd.cut(p.score_differential,[-np.inf,-8,-1,7,np.inf],labels=["trail8","trail1","close_or_lead","lead8"]).astype(str)
    p["clock_group"]=pd.cut(p.half_seconds_remaining,[-1,120,600,1800],labels=["late","middle","early"]).astype(str)
    p["dropback"]=(p.family=="dropback").astype(float)
    depth=pd.cut(p.air_yards,[-np.inf,-1,9,19,np.inf],labels=["behind","short","intermediate","deep"]).astype("string")
    p["subtype"]=pd.Series("unknown",index=p.index,dtype="string")
    run=p.family.eq("designed_run")&p.run_location.isin(["left","middle","right"])
    p.loc[run,"subtype"]="run_"+p.loc[run,"run_location"].astype("string")
    target=p.target_observed&p.air_yards.notna()&p.pass_location.isin(["left","middle","right"])
    p.loc[target,"subtype"]="target_"+depth.loc[target]+"_"+p.loc[target,"pass_location"].astype("string")
    p.loc[p.family.eq("dropback")&p.sack.eq(1),"subtype"]="sack"
    p.loc[p.family.eq("dropback")&p.qb_scramble.eq(1),"subtype"]="scramble"
    p["subtype"]=p.subtype.astype(str)
    p["epa"]=pd.to_numeric(p.epa,errors="coerce").replace([np.inf,-np.inf],np.nan)
    p["sack_outcome"]=p.sack.where(p.family.eq("dropback")).astype(float)
    if p.duplicated(["game_id","play_id"]).any():raise ValueError("duplicate play")
    return p

def prior_history(p,season,week,cutoff):
    return p.loc[p.gameday.lt(cutoff)&p.season.ge(season-3)&((p.season<season)|(p.season.eq(season)&p.week.lt(week)))].copy()

def smooth(train,test,keys,target,prior,strength):
    a=train.groupby(keys,observed=True)[target].agg(["sum","count"]).reset_index()
    z=test[keys].merge(a,on=keys,how="left",validate="many_to_one",sort=False)
    n=z["count"].fillna(0).to_numpy(float)
    return (z["sum"].fillna(0).to_numpy(float)+strength*prior)/(n+strength)

def contextual(train,test,target,conditional_keys=()):
    base=np.full(len(test),float(train[target].mean()))
    # Hierarchy reduces sparsity without discarding broad field and score state.
    k=list(conditional_keys)
    if k:base=smooth(train,test,k,target,base,150.)
    base=smooth(train,test,k+UNIT_STATE,target,base,100.)
    base=smooth(train,test,k+STATE,target,base,120.)
    return base

def recent_unit_rows(train,side):
    g=train[[side,"game_id","gameday"]].drop_duplicates().sort_values(["gameday","game_id"])
    g=g.groupby(side,sort=False).tail(8)
    return train.merge(g[[side,"game_id"]],on=[side,"game_id"],validate="many_to_one")

def residual(train,test,side,keys,base,strength):
    # The observed-minus-expected rate on each side is estimated separately.
    g=recent_unit_rows(train,side)
    return smooth(g,test,[side]+list(keys),"residual",base,strength)

def predict(train,test,target,conditional_keys=(),prob=False):
    train=train.loc[train[target].notna()].copy()
    base=contextual(train,test,target,conditional_keys)
    train["residual"]=train[target].to_numpy()-contextual(train,train,target,conditional_keys)
    zero=np.zeros(len(test))
    o=residual(train,test,"team",[],zero,100.)
    d=residual(train,test,"opponent_team",[],zero,100.)
    # Conditional residuals shrink toward the overall team residual, not zero.
    keys=list(conditional_keys)+UNIT_STATE
    os=residual(train,test,"team",keys,o,120.)
    ds=residual(train,test,"opponent_team",keys,d,120.)
    # Compare generic and context-specific unit effects on identical plays.
    pred={"context":base,"context_offense":base+o,"context_both_generic":base+o+d,
          "context_both_specific":base+os+ds}
    if prob:pred={k:np.clip(v,.005,.995) for k,v in pred.items()}
    return pred

def outcome_losses(test,pred,target,label):
    y=test[target].to_numpy(float)
    rows=[]
    for name,v in pred.items():
        z=test[["game_id","season","week"]].copy()
        z["task"]=label;z["variant"]=name
        z["loss"]=-(y*np.log(v)+(1-y)*np.log(1-v)) if label in ("select_dropback","execute_sack") else np.abs(y-v)
        z["squared_error"]=(y-v)**2
        rows.append(z)
    return rows

def evaluate(p):
    rows=[]
    for (season,week),test in p.loc[p.season.ge(2023)].groupby(["season","week"]):
        train=prior_history(p,season,week,test.gameday.min())
        if len(train)<5000:continue
        # Play selection uses only actual state at snap, not eventual play type.
        rows+=outcome_losses(test,predict(train,test,"dropback",prob=True),"dropback","select_dropback")
        te=test.loc[test.epa.notna()]
        # Actual family is a conditional execution input. Subtype is a
        # realized event/target; this is a diagnostic, NOT a pre-snap forecast.
        rows+=outcome_losses(te,predict(train,te,"epa",["family"]),"epa","execute_epa_given_family")
        rows+=outcome_losses(te,predict(train,te,"epa",["family","subtype"]),"epa","diagnostic_epa_given_realized_subtype")
        tr=train.loc[train.family.eq("dropback")];te=test.loc[test.family.eq("dropback")&test.sack_outcome.notna()]
        rows+=outcome_losses(te,predict(tr,te,"sack_outcome",prob=True),"sack_outcome","execute_sack")
        print("MATCHUP_WEEK",int(season),int(week),len(test),flush=True)
    return pd.concat(rows,ignore_index=True)

def summarize(losses):
    rng=np.random.default_rng(42);rows=[]
    for (season,task),g in losses.groupby(["season","task"]):
        base=g.loc[g.variant.eq("context")].groupby("game_id").loss.agg(["sum","count"])
        for name,v in g.groupby("variant"):
            a=v.groupby("game_id").loss.agg(["sum","count"]).join(base,rsuffix="_base",how="inner")
            if len(a)!=len(base) or not a["count"].eq(a.count_base).all():raise ValueError("unmatched samples")
            n=a["count"].to_numpy();d=(a["sum"]-a.sum_base).to_numpy()
            ix=rng.integers(0,len(a),size=(500,len(a)))
            boot=d[ix].sum(axis=1)/n[ix].sum(axis=1)
            rows.append({"season":int(season),"task":task,"variant":name,"plays":len(v),"games":len(a),
                         "loss":float(v.loss.mean()),"mse":float(v.squared_error.mean()),"delta":float(d.sum()/n.sum()),
                         "game_bootstrap_95":[float(x) for x in np.quantile(boot,[.025,.975])]})
    return rows

def main():
    p=argparse.ArgumentParser();p.add_argument("--end",type=int,required=True);p.add_argument("--output-dir",default="reports/play_matchup_research");a=p.parse_args()
    configure_cache(Path(".nfl_cache"));out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True)
    frames=[]
    for year in range(2020,a.end+1):
        s=normalize_schedule(load_nflverse_schedules([year]).to_pandas())
        s=s.loc[s.game_type.eq("REG")&s.home_score.notna()&s.away_score.notna()]
        raw=nfl.load_pbp([year]).select(COLS).to_pandas()
        f=prepare(raw,s);frames.append(f)
        print("MATCHUP_SOURCE",json.dumps({"season":year,"eligible":len(f),"families":f.family.value_counts().to_dict(),"subtypes":f.subtype.value_counts().to_dict()}),flush=True)
    x=pd.concat(frames,ignore_index=True);loss=evaluate(x);r=summarize(loss)
    loss.to_parquet(out/"paired_play_losses.parquet",index=False)
    pd.DataFrame(r).to_csv(out/"comparisons.csv",index=False)
    (out/"report.json").write_text(json.dumps({"results":r,"limitations":["Actual state at snap is not a pregame input.","Actual target depth/direction, sack and scramble are realized outcomes, not known at play call; subtype study is diagnostic only.","Opponent effects describe opponent historical production allowed/faced, not causal or strength-adjusted ratings.","Unit effects use eight prior games; fixed smoothing; retrospective exploratory folds.","Game-cluster bootstrap does not capture all temporal dependence.","No verified starter assignments, FTN coverage-type or player availability inputs in this study. No production model or simulator."]},indent=2)+"\n")
    print("MATCHUP_RESULTS",json.dumps(r),flush=True)
if __name__=="__main__":main()
