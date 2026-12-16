"""Pregame player production benchmark using only prior completed games.

No actual current-game actor, state, or family volume is used in a prediction.
Named candidates come from the team's prior eight games; all others aggregate
to OTHER. Evaluates analytical yardage, not official box-score props.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import nflreadpy as nfl
from player_execution_research import make_tasks
from play_matchup_research import COLS
from nfl_edge import configure_cache,normalize_schedule
from schedule_loader import load_nflverse_schedules

KEY=["game_id","season","week","gameday","team","opponent_team"]
OTHER="__OTHER__"
def aggregate(p,metric):
    x=p.groupby(KEY+["actor_id"],observed=True)[metric].agg(yards="sum",observed="count",opportunities="size").reset_index()
    # Do not treat unobserved yardage as zero.
    x["yards"]=x.yards.where(x.observed.eq(x.opportunities))
    return x

def priors(frame,season,week,date):
    return frame.loc[frame.gameday.lt(date)&frame.season.ge(season-2)&((frame.season<season)|(frame.season.eq(season)&frame.week.lt(week)))]

def last_games(x,n):
    return x[["game_id","gameday"]].drop_duplicates().sort_values(["gameday","game_id"]).tail(n).game_id

def predictions(history,team,opponent):
    off=history.loc[history.team.eq(team)]
    de=history.loc[history.opponent_team.eq(opponent)]
    ids8=last_games(off,8);ids3=last_games(off,3)
    if len(ids3)<3:return None
    h8=off.loc[off.game_id.isin(ids8)]
    h3=off.loc[off.game_id.isin(ids3)]
    support=sorted(h8.actor_id.unique())
    # All variants have identical prior-only candidate support.
    ids=support+[OTHER]
    if h3.yards.isna().any():return None
    counts=h3.groupby("actor_id").opportunities.sum().reindex(support,fill_value=0).to_numpy(float)
    shares=np.append(.95*(counts+.5)/(counts+.5).sum(),.05)
    off_volume=h3.opportunities.sum()/len(ids3)
    dg=last_games(de,8);d8=de.loc[de.game_id.isin(dg)]
    def_volume=d8.opportunities.sum()/len(dg) if len(dg)>=3 else off_volume
    volume=.75*off_volume+.25*def_volume
    observed=history.loc[history.yards.notna()]
    if observed.empty:return None
    league=observed.yards.sum()/observed.opportunities.sum()
    def_valid=d8.loc[d8.yards.notna()]
    off_valid=h8.loc[h8.yards.notna()]
    off_rate=(off_valid.yards.sum()+50*league)/(off_valid.opportunities.sum()+50)
    def_rate=(def_valid.yards.sum()+50*league)/(def_valid.opportunities.sum()+50)
    unit_rate=.5*off_rate+.5*def_rate
    rates=[]
    for a in support:
        g=observed.loc[observed.actor_id.eq(a)]
        g=g.loc[g.game_id.isin(last_games(g,16))]
        personal=(g.yards.sum()+50*league)/(g.opportunities.sum()+50)
        rates.append(unit_rate+.5*(personal-league))
    rates=np.append(rates,unit_rate)
    recent_yards=h3.groupby("actor_id").yards.sum().reindex(support,fill_value=0).to_numpy(float)/len(ids3)
    baseline=np.append(recent_yards,0.)
    return ids,{"recent_per_game":(np.append(counts/len(ids3),0.),baseline),
                "factor_units":(volume*shares,volume*shares*unit_rate),
                "factor_player":(volume*shares,volume*shares*rates)}

def evaluate(frame,schedule,role):
    # Scheduled completed games define the test teams and dates. Current
    # actor identities are read only after the predictions have been formed.
    games=pd.concat([schedule.rename(columns={"home_team":"team","away_team":"opponent_team"})[KEY],
                     schedule.rename(columns={"away_team":"team","home_team":"opponent_team"})[KEY]],ignore_index=True)
    rows=[]
    for (year,week),g in games.loc[games.season.ge(2023)].groupby(["season","week"]):
        history=priors(frame,year,week,g.gameday.min())
        actual_week=frame.loc[frame.game_id.isin(g.game_id)]
        for r in g.itertuples(index=False):
            result=predictions(history,r.team,r.opponent_team)
            if result is None:continue
            ids,variants=result
            actual=actual_week.loc[actual_week.game_id.eq(r.game_id)&actual_week.team.eq(r.team)]
            if actual.empty or actual.yards.isna().any():continue
            y=actual.groupby("actor_id")[["yards","opportunities"]].sum()
            unknown=y.loc[~y.index.isin(ids[:-1])].sum()
            count=np.append(y.opportunities.reindex(ids[:-1],fill_value=0).to_numpy(float),unknown.opportunities)
            yards=np.append(y.yards.reindex(ids[:-1],fill_value=0).to_numpy(float),unknown.yards)
            for name,(pcount,pyards) in variants.items():
                if not np.isfinite(pcount).all() or not np.isfinite(pyards).all():raise ValueError("Nonfinite prediction")
                z=pd.DataFrame({"actor_id":ids,"actual_count":count,"pred_count":pcount,"actual_yards":yards,"pred_yards":pyards})
                z["game_id"]=r.game_id;z["team"]=r.team;z["season"]=year;z["role"]=role;z["variant"]=name
                rows.append(z)
    if not rows:raise ValueError("No evaluation rows")
    return pd.concat(rows,ignore_index=True)

def summary(x):
    rows=[]
    for (year,role,variant),g in x.groupby(["season","role","variant"]):
        named=g.loc[g.actor_id.ne(OTHER)]
        # Evaluate every named prior candidate, including zero-opportunity
        # games. No retrospective minimum current-game volume filter.
        team=g.groupby(["game_id","team"])[["actual_yards","pred_yards","actual_count","pred_count"]].sum()
        rows.append({"season":int(year),"role":role,"variant":variant,"team_games":len(team),"named_player_games":len(named),
                     "named_yards_mae":float(np.abs(named.actual_yards-named.pred_yards).mean()),
                     "named_count_mae":float(np.abs(named.actual_count-named.pred_count).mean()),
                     "team_yards_mae":float(np.abs(team.actual_yards-team.pred_yards).mean()),
                     "team_count_mae":float(np.abs(team.actual_count-team.pred_count).mean()),
                     "other_actual_opportunity_share":float(g.loc[g.actor_id.eq(OTHER),"actual_count"].sum()/g.actual_count.sum())})
    return rows

def main():
    a=argparse.ArgumentParser();a.add_argument("--end",type=int,required=True);a.add_argument("--output-dir",default="reports/pregame_player");a=a.parse_args()
    configure_cache(Path(".nfl_cache"));out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True)
    fs={"receiver":[],"rusher":[]};ss=[]
    for year in range(2020,a.end+1):
        s=normalize_schedule(load_nflverse_schedules([year]).to_pandas())
        s=s.loc[s.game_type.eq("REG")&s.home_score.notna()&s.away_score.notna()].copy()
        s["gameday"]=pd.to_datetime(s.gameday);ss.append(s)
        raw=nfl.load_pbp([year]).select(list(dict.fromkeys(COLS+["rusher_player_id","receiving_yards"]))).to_pandas()
        for role,p in make_tasks(raw,s).items():
            fs[role].append(aggregate(p,"receiving_yards" if role=="receiver" else "rushing_yards"))
    schedule=pd.concat(ss,ignore_index=True)
    x=pd.concat([evaluate(pd.concat(f,ignore_index=True),schedule,role) for role,f in fs.items()],ignore_index=True)
    r=summary(x);pd.DataFrame(r).to_csv(out/"comparisons.csv",index=False)
    x.to_parquet(out/"paired_predictions.parquet",index=False)
    (out/"report.json").write_text(json.dumps({"results":r,"limitations":["Regulation qualifying identified targets and designed runs, not official player totals.","All named candidates from prior eight team games, new actors pooled as OTHER; no roster or injury adjustment.","Actual game state, family volume and actor identity are not predictors. Earlier dates/weeks only. Retrospective corrected source data.","Volume 75% recent offense and 25% opposing defense, fixed prior and weights, not optimized. No learned calibration or distributional forecast.","Rows with missing current observed yardage or absent family are excluded; report sample size; not full inactive roster coverage. No production promotion."]},indent=2)+"\n")
    print("PREGAME_PLAYER_RESULTS",json.dumps(r),flush=True)
if __name__=="__main__":main()
