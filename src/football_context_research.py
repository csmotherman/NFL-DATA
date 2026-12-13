"""Research pace, opponent context, and QB identity before model design.

This is descriptive analysis. Historical QB assignment is inferred AFTER a game
and therefore is conditional research, not a deployable pregame starter signal.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import nflreadpy as nfl
from data_join_audit import play_masks
from nfl_edge import configure_cache,normalize_schedule
from schedule_loader import load_nflverse_schedules
from data_contract import normalize_teams

PACE_COLUMNS="""game_id play_id season week season_type posteam defteam play_type qb_kneel qb_spike two_point_attempt extra_point_attempt qb_dropback qb_scramble pass_attempt sack receiver_player_id passer_player_id complete_pass field_goal_attempt down fixed_drive qtr game_seconds_remaining half_seconds_remaining score_differential no_huddle""".split()

def pace_facts(p):
    """Regulation-only volume and elapsed game-clock intervals, not wall time.
    A scrimmage drive is a possession with >=1 eligible scrimmage snap.
    It is not a count of all drives (e.g. kick-only possessions omitted).
    """
    p=normalize_teams(p.rename(columns={"posteam":"team","defteam":"opponent_team"}))
    p=p.loc[p.qtr.between(1,4)].copy()
    if p.duplicated(["game_id","play_id"]).any():raise ValueError("Duplicate PBP keys")
    p=p.sort_values(["game_id","play_id"])
    p["scrim"]=play_masks(p)["scrimmage"]&p.team.notna()&p.opponent_team.notna()
    # Compute intervals on consecutive source records. Administrative events,
    # penalties and special teams break the interval; never bridge them.
    prev=p.groupby("game_id",sort=False)
    gap=prev.game_seconds_remaining.shift()-p.game_seconds_remaining
    eligible=p.scrim&prev.scrim.shift().eq(True)&p.fixed_drive.notna()&p.fixed_drive.eq(prev.fixed_drive.shift())&p.qtr.eq(prev.qtr.shift())&p.team.eq(prev.team.shift())&gap.between(0,120)
    p["clock_interval"]=gap.where(eligible)
    p["neutral_interval"]=p.clock_interval.where(p.score_differential.abs().le(7)&p.half_seconds_remaining.gt(120))
    p=p.loc[p.scrim].copy()
    keys=["game_id","season","week","team","opponent_team"]
    g=p.groupby(keys,observed=True)
    out=g.agg(regulation_snaps=("play_id","size"),scrimmage_drives=("fixed_drive","nunique"),
              drive_id_known=("fixed_drive","count"),clock_seconds=("clock_interval","sum"),
              clock_intervals=("clock_interval","count"),neutral_seconds=("neutral_interval","sum"),
              neutral_intervals=("neutral_interval","count")).reset_index()
    if (out.clock_seconds<0).any():raise ValueError("Negative elapsed time")
    return out

def lag_profiles(frame,metrics,identity="team",windows=(3,8)):
    """Each row must represent a single game at the chosen identity grain.
    Require prior week and prior kickoff date; combine sums/denominators.
    """
    data=frame.sort_values([identity,"gameday","game_id"]).reset_index(drop=True)
    out=[]
    for _,g in data.groupby(identity,sort=False):
        for i,r in enumerate(g.itertuples(index=False)):
            prior=g.iloc[:i]
            prior=prior.loc[prior.gameday.lt(r.gameday)&((prior.season<r.season)|((prior.season==r.season)&(prior.week<r.week)))&prior.season.ge(r.season-1)]
            row={"game_id":r.game_id,"team":r.team,"season":r.season,"week":r.week}
            if identity!="team":row[identity]=getattr(r,identity)
            for w in windows:
                a=prior.tail(w)
                for name,n,d,min_n in metrics:
                    den=a[d].sum()
                    row[f"{name}_{w}"]=float(a[n].sum()/den) if den>=min_n else np.nan
                    row[f"{name}_{w}_n"]=float(den)
            out.append(row)
    return pd.DataFrame(out)

def correlations(frame,features,targets,label):
    rows=[]
    for feature in features:
        for target in targets:
            z=frame[[feature,target]].replace([np.inf,-np.inf],np.nan).dropna()
            if len(z)<100 or z[feature].nunique()<3 or z[target].nunique()<3:continue
            r=spearmanr(z[feature],z[target]).statistic
            if np.isfinite(r):rows.append({"sample":label,"feature":feature,"target":target,"n":len(z),"rho":round(float(r),4)})
    return rows

def paired_context(facts,schedule,pace):
    schedule=schedule.copy()
    schedule["gameday"]=pd.to_datetime(schedule.gameday)
    games=pd.concat([schedule[["game_id","gameday","home_team","away_team","home_score","away_score"]].rename(columns={"home_team":"team","away_team":"opponent_team","home_score":"points","away_score":"allowed"}),schedule[["game_id","gameday","home_team","away_team","home_score","away_score"]].rename(columns={"away_team":"team","home_team":"opponent_team","away_score":"points","home_score":"allowed"})],ignore_index=True)
    metrics=["epa_per_play","dropback_epa","designed_rush_epa","dropback_rate","sack_rate","is_motion_rate","no_huddle_rate","shotgun_rate"]
    keys=["game_id","team","season","week"]
    f=facts.loc[facts.role.eq("team")&facts.split.eq("all")&facts.metric.isin(metrics)].copy()
    wide=f.pivot(index=keys,columns="metric",values=["numerator","denominator"])
    wide.columns=[f"{a}_{b}" for a,b in wide.columns]
    base=games.merge(wide.reset_index(),on=["game_id","team"],validate="one_to_one")
    base=base.merge(pace,on=keys+["opponent_team"],validate="one_to_one")
    base["game_count"]=1
    base["margin"]=base.points-base.allowed
    specs=[(m,"numerator_"+m,"denominator_"+m,10) for m in metrics]
    specs += [("snaps","regulation_snaps","game_count",2),("drives","scrimmage_drives","game_count",2),
              ("clock","clock_seconds","clock_intervals",20),("neutral_clock","neutral_seconds","neutral_intervals",20)]
    # Defense is the opposing offense's measured output, not a sign-flipped rate.
    defense=base.copy();defense[["team","opponent_team"]]=defense[["opponent_team","team"]].to_numpy()
    off=lag_profiles(base,specs);de=lag_profiles(defense,specs)
    de=de.drop(columns=["season","week"]).rename(columns={"team":"opponent_team",**{c:"opp_def_"+c for c in de if c not in ["game_id","team","season","week"]}})
    out=base.merge(off,on=keys,validate="one_to_one").merge(de,on=["game_id","opponent_team"],validate="one_to_one")
    for m in metrics:out["actual_"+m]=out["numerator_"+m]/out["denominator_"+m].replace(0,np.nan)
    out["actual_clock"]=out.clock_seconds/out.clock_intervals.replace(0,np.nan)
    out["actual_neutral_clock"]=out.neutral_seconds/out.neutral_intervals.replace(0,np.nan)
    return out,specs

def qb_context(facts,schedule,panel):
    # Dominant identified passer is measured postgame. Require >=60% of team
    # dropbacks attributed to this passer; unknown IDs remain unassigned.
    q=facts.loc[facts.role.eq("qb")&facts.split.eq("all")&facts.metric.eq("qb_epa"),["game_id","season","week","team","player_id","numerator","denominator","eligible"]].copy()
    q=q.rename(columns={"numerator":"qb_sum","denominator":"qb_n","eligible":"qb_eligible"})
    q=q.merge(schedule[["game_id","gameday"]],on="game_id",validate="many_to_one")
    q["gameday"]=pd.to_datetime(q.gameday)
    if q.duplicated(["game_id","player_id"]).any():raise ValueError("Ambiguous QB/game keys")
    h=lag_profiles(q,[("individual_qb_epa","qb_sum","qb_n",30)],identity="player_id",windows=(8,))
    dominant=q.sort_values(["qb_eligible","player_id"],ascending=[False,True]).drop_duplicates(["game_id","team"])
    actual=panel[["game_id","team","denominator_dropback_epa","points","margin","actual_dropback_epa","dropback_epa_8"]]
    dominant=dominant.merge(actual,on=["game_id","team"],validate="one_to_one")
    dominant=dominant.loc[dominant.qb_eligible.ge(.60*dominant.denominator_dropback_epa)]
    dominant=dominant.merge(h,on=["game_id","team","player_id","season","week"],validate="one_to_one")
    dominant=dominant.sort_values(["team","gameday"])
    prev=dominant.groupby("team").player_id.shift()
    dominant["qb_changed"]=prev.notna()&prev.ne(dominant.player_id)
    # Same observations, both predictors available. No historical known-starter claim.
    results=[]
    for name,group in [("all",dominant),("changed",dominant.loc[dominant.qb_changed]),("unchanged",dominant.loc[~dominant.qb_changed])]:
        z=group[["individual_qb_epa_8","dropback_epa_8","actual_dropback_epa","points"]].dropna()
        for target in ("actual_dropback_epa","points"):
            if len(z)<30:continue
            results.append({"sample":name,"target":target,"n":len(z),
                            "qb_rho":round(float(spearmanr(z.individual_qb_epa_8,z[target]).statistic),4),
                            "team_rho":round(float(spearmanr(z.dropback_epa_8,z[target]).statistic),4)})
    return results

def main():
    p=argparse.ArgumentParser();p.add_argument("--start",type=int,default=2014);p.add_argument("--end",type=int,required=True)
    p.add_argument("--facts-dir",default="reports/football_facts");p.add_argument("--output-dir",default="reports/football_context")
    a=p.parse_args();configure_cache(Path(".nfl_cache"));out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True)
    years=list(range(a.start,a.end+1))
    schedule=normalize_schedule(load_nflverse_schedules(years).to_pandas())
    schedule=schedule.loc[schedule.game_type.eq("REG")&schedule.home_score.notna()&schedule.away_score.notna()]
    pace=[];facts=[]
    for y in years:
        raw=nfl.load_pbp([y]).select(PACE_COLUMNS).to_pandas()
        raw=raw.loc[raw.season_type.eq("REG")&raw.game_id.isin(schedule.game_id)]
        pace.append(pace_facts(raw))
        f=pd.read_parquet(Path(a.facts_dir)/f"facts_{y}.parquet")
        facts.append(f.loc[f.role.eq("team")|f.role.eq("qb")])
    f=pd.concat(facts,ignore_index=True);pace=pd.concat(pace,ignore_index=True)
    pace.to_parquet(out/"pace_facts.parquet",index=False)
    panel,specs=paired_context(f,schedule,pace)
    panel.to_parquet(out/"context_panel.parquet",index=False)
    predictors=[f"{name}_{w}" for name,*_ in specs for w in (3,8)]
    predictors += ["opp_def_"+c for c in predictors]
    targets=["points","margin","regulation_snaps","scrimmage_drives","actual_clock","actual_neutral_clock","actual_dropback_rate","actual_epa_per_play"]
    results=correlations(panel,predictors,targets,"all")
    results+=correlations(panel.loc[panel.season.eq(a.end-1)],predictors,targets,"last_full_season")
    report=pd.DataFrame(results);report.to_csv(out/"context_associations.csv",index=False)
    for target in targets:
        z=report.loc[report.target.eq(target)&report["sample"].eq("all")].assign(abs_r=lambda x:x.rho.abs()).nlargest(5,"abs_r")
        print("CONTEXT",target,z.to_json(orient="records"),flush=True)
    qb=qb_context(f,schedule,panel)
    print("QB_CONDITIONAL",json.dumps(qb),flush=True)
    info={"team_games":len(panel),"pace_rows":len(pace),"qb_comparison":qb,
          "limitations":["Conditional actual QB assignment is retrospective; not a live pregame input.","Defense measures are raw allowed production, not opponent-adjusted ratings.","Clock intervals are selected consecutive eligible snaps, include clock stoppage effects and are not wall time.","Scrimmage-drive counts exclude possessions without eligible scrimmage plays; no possession simulator."],
          "method":"Prior three/eight games; same-game and same-week data excluded; correlations descriptive."}
    (out/"context_report.json").write_text(json.dumps(info,indent=2,allow_nan=False)+"\n")
    print("CONTEXT_REPORT",json.dumps(info),flush=True)
if __name__=="__main__":main()
