"""Reconcile PBP-derived counts with nflverse team/player stat tables.

This is a cross-table consistency check, not independent charting verification.
Official box-score attempts/carries include clock-management plays; the
analytical scrimmage population excludes kneels/spikes and reclassifies
scrambles as dropbacks. Never silently force them to match.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import nflreadpy as nfl
from data_contract import normalize_teams
from nfl_edge import normalize_schedule,configure_cache
from schedule_loader import load_nflverse_schedules
from data_join_audit import audit_join,play_masks

COLS="""game_id play_id season week season_type posteam defteam play_type qb_kneel qb_spike two_point_attempt extra_point_attempt qb_dropback qb_scramble pass_attempt sack receiver_player_id passer_player_id rusher_player_id complete_pass field_goal_attempt down rush_attempt passing_yards rushing_yards receiving_yards interception yards_gained lateral_rush lateral_reception lateral_return lateral_receiver_player_id lateral_receiving_yards lateral_rusher_player_id lateral_rushing_yards epa""".split()
TEAM_METRICS=["attempts","completions","sacks_suffered","carries","passing_yards","rushing_yards","passing_interceptions"]
PLAYER_METRICS=["attempts","completions","sacks_suffered","carries","passing_yards","rushing_yards","passing_interceptions","receptions","receiving_yards"]
TEAM_KEYS=["game_id","team"]
PLAYER_KEYS=["game_id","team","player_id"]

def extract(p):
    p=normalize_teams(p.rename(columns={"posteam":"team","defteam":"opponent_team"}))
    if p.duplicated(["game_id","play_id"]).any():raise ValueError("Duplicate PBP keys")
    p=p.loc[p.team.notna()].copy()
    m=play_masks(p)
    # Conversion-excluded official-count candidate, including kneels/spikes if recorded as
    # legal plays. Separately record all source flags for definition diagnosis.
    legal=p.play_type.isin(["pass","run","qb_kneel","qb_spike"])&~(p.two_point_attempt.eq(1).fillna(False)|p.extra_point_attempt.eq(1).fillna(False))
    attempts=legal&p.pass_attempt.eq(1)&~p.sack.eq(1)
    completions=attempts&p.complete_pass.eq(1)
    sacks=legal&p.sack.eq(1)
    rushes=legal&p.rush_attempt.eq(1)
    ints=attempts&p.interception.eq(1)
    def y(field,mask):
        return pd.to_numeric(p[field],errors="coerce").where(mask,0)
    flags={"attempts":attempts,"completions":completions,"sacks_suffered":sacks,"carries":rushes,
           "passing_interceptions":ints,"receptions":completions}
    for c,v in flags.items():p[c]=v.astype(int)
    p["passing_yards"]=y("passing_yards",completions)
    p["rushing_yards"]=y("rushing_yards",rushes)
    p["receiving_yards"]=y("receiving_yards",completions)
    p["analytic_snaps"]=m["scrimmage"].astype(int);p["analytic_dropbacks"]=m["dropback"].astype(int)
    p["analytic_designed_runs"]=m["designed_rush"].astype(int)
    p["kneels"]=p.qb_kneel.eq(1).astype(int);p["spikes"]=p.qb_spike.eq(1).astype(int)
    p["scrambles"]=p.qb_scramble.eq(1).astype(int)
    p["lateral_events"]=p[["lateral_rush","lateral_reception","lateral_return"]].eq(1).any(axis=1).astype(int)
    p["nonlegal_attempt_flags"]=(~legal&p.pass_attempt.eq(1)).astype(int)
    p["nonlegal_rush_flags"]=(~legal&p.rush_attempt.eq(1)).astype(int)
    extra=["analytic_snaps","analytic_dropbacks","analytic_designed_runs","kneels","spikes","scrambles","lateral_events","nonlegal_attempt_flags","nonlegal_rush_flags"]
    team=p.groupby(TEAM_KEYS,observed=True)[TEAM_METRICS+extra].sum(min_count=1).reset_index()
    # Aggregate by roles; lateral recipients/rushers intentionally excluded
    # from this candidate. Report missing role IDs and mismatches.
    roles=[("passer_player_id",["attempts","completions","sacks_suffered","passing_yards","passing_interceptions"],attempts|sacks),
           ("rusher_player_id",["carries","rushing_yards"],rushes),
           ("receiver_player_id",["receptions","receiving_yards"],completions)]
    parts=[];unknown={}
    for pid,metrics,mask in roles:
        unknown[pid]=int((mask&p[pid].isna()).sum())
        a=p.loc[mask&p[pid].notna()].rename(columns={pid:"player_id"})
        parts.append(a.groupby(PLAYER_KEYS,observed=True)[metrics].sum(min_count=1).reset_index())
    players=parts[0]
    for part in parts[1:]:players=players.merge(part,on=PLAYER_KEYS,how="outer",validate="one_to_one")
    # Preserve the original candidate for diagnostics. Add separate lateral
    # yardage credits to the explicitly identified final lateral recipient.
    # Do not award a second reception or carry. Multiple laterals are not
    # fully recoverable from the source; residual discrepancies stay visible.
    for flag,pid,yards,metric in [("lateral_reception","lateral_receiver_player_id","lateral_receiving_yards","receiving_yards"),("lateral_rush","lateral_rusher_player_id","lateral_rushing_yards","rushing_yards")]:
        l=p.loc[p[flag].eq(1)&p[pid].notna()&p[yards].notna(),TEAM_KEYS+[pid,yards]].copy()
        l=l.rename(columns={pid:"player_id",yards:"lateral_yards"})
        l=l.groupby(PLAYER_KEYS,observed=True).lateral_yards.sum().reset_index()
        players=players.merge(l,on=PLAYER_KEYS,how="outer",validate="one_to_one")
        players[metric+"_with_laterals"]=players[metric].fillna(0)+players.lateral_yards.fillna(0)
        players=players.drop(columns="lateral_yards")
    lateral=p.loc[p.lateral_rush.eq(1)&p.lateral_rushing_yards.notna()].groupby(TEAM_KEYS).lateral_rushing_yards.sum().rename("lateral_rush_extra").reset_index()
    team=team.merge(lateral,on=TEAM_KEYS,how="left",validate="one_to_one")
    team["rushing_yards_with_laterals"]=team.rushing_yards+team.lateral_rush_extra.fillna(0)
    return team,players,unknown

def compare(candidate,reference,keys,metrics):
    missing=set(keys+metrics)-set(reference)
    if missing:raise ValueError(f"Reference fields missing: {sorted(missing)}")
    if reference.duplicated(keys).any() or candidate.duplicated(keys).any():raise ValueError("Duplicate stat keys")
    # For player-only stat rows, no attributed opportunity for a metric is a
    # candidate count of zero, not an observed zero in the reference data.
    joined=reference[keys+metrics].merge(candidate,on=keys,how="outer",suffixes=("_ref","_pbp"),indicator=True,validate="one_to_one")
    rows=[];errors=[]
    for metric in metrics:
        r=pd.to_numeric(joined[metric+"_ref"],errors="coerce")
        p=pd.to_numeric(joined[metric+"_pbp"],errors="coerce")
        if "player_id" in keys:p=p.fillna(0)
        valid=r.notna()&p.notna()
        diff=p-r
        mismatch=valid&diff.abs().gt(1e-8)
        rows.append({"metric":metric,"reference_observed":int(r.notna().sum()),"compared":int(valid.sum()),"matches":int((valid&~mismatch).sum()),
                     "mismatches":int(mismatch.sum()),"match_rate":float((valid&~mismatch).sum()/valid.sum()) if valid.any() else None,
                     "total_difference":float(diff.loc[valid].sum()),"max_abs_difference":float(diff.loc[valid].abs().max()) if valid.any() else None})
        z=joined.loc[mismatch,keys].copy();z["metric"]=metric;z["reference"]=r.loc[mismatch];z["pbp"]=p.loc[mismatch];z["difference"]=diff.loc[mismatch];errors.append(z)
    return rows,pd.concat(errors,ignore_index=True),audit_join(reference,candidate,keys)

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--start",type=int,default=2014);ap.add_argument("--end",type=int,required=True);ap.add_argument("--output-dir",default="reports/boxscore_audit");a=ap.parse_args()
    out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True);configure_cache(Path(".nfl_cache"));results=[]
    for year in range(a.start,a.end+1):
        s=normalize_schedule(load_nflverse_schedules([year]).to_pandas())
        s=s.loc[s.game_type.eq("REG")&s.home_score.notna()&s.away_score.notna()]
        p=nfl.load_pbp([year]).select(COLS).to_pandas()
        p=p.loc[p.season_type.eq("REG")&p.game_id.isin(s.game_id)]
        team,player,unknown=extract(p)
        refs=[("team",team,nfl.load_team_stats([year]).to_pandas(),TEAM_KEYS,TEAM_METRICS),
              ("player",player,nfl.load_player_stats([year],summary_level="week").to_pandas(),PLAYER_KEYS,PLAYER_METRICS)]
        for grain,candidate,ref,keys,metrics in refs:
            ref=normalize_teams(ref.loc[ref.game_id.isin(s.game_id)].copy())
            rows,err,join=compare(candidate,ref,keys,metrics)
            err.to_csv(out/f"{grain}_mismatches_{year}.csv",index=False)
            r={"season":year,"grain":grain,"key_audit":join,"metrics":rows,"unidentified_roles":unknown if grain=="player" else {},
               "analytical_population_totals":{c:int(team[c].sum()) for c in ("analytic_snaps","analytic_dropbacks","analytic_designed_runs","kneels","spikes","scrambles","lateral_events","nonlegal_attempt_flags","nonlegal_rush_flags")} if grain=="team" else {}}
            alt=candidate.copy()
            alt_metrics=[m for m in metrics if m+"_with_laterals" in alt]
            for m in alt_metrics:alt[m]=alt[m+"_with_laterals"]
            alt_rows,alt_errors,_=compare(alt,ref,keys,alt_metrics)
            alt_errors.to_csv(out/f"{grain}_lateral_adjusted_mismatches_{year}.csv",index=False)
            r["lateral_adjusted_metrics"]=alt_rows
            results.append(r);print("BOX_AUDIT",json.dumps(r),flush=True)
        team.to_parquet(out/f"team_count_candidates_{year}.parquet",index=False)
    (out/"boxscore_audit.json").write_text(json.dumps({"results":results,"status":"research_only",
       "limitations":["Same nflverse ecosystem; this is cross-table reconciliation, not independent source verification.","Candidate official masks and role attribution must be reviewed against mismatches; no analytical features changed.","Player references can include rows with no offensive opportunities; compare counts and key coverage separately.","Lateral events may require multiple-player attribution."]},indent=2,allow_nan=False)+"\n")
if __name__=="__main__":main()
