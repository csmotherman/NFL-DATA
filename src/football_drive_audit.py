"""Validate possession records and scoring-event accounting before modeling.

The upstream total_home_score/total_away_score are PRE-play. Use explicit
posteam_score_post/defteam_score_post to map post-play scores, and reconcile
all scoring deltas against the schedule. No inferred missing points.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import pandas as pd
import numpy as np
import nflreadpy as nfl
from data_contract import normalize_teams
from data_join_audit import play_masks
from nfl_edge import normalize_schedule,configure_cache
from schedule_loader import load_nflverse_schedules

COLS="""game_id play_id season week season_type home_team away_team posteam defteam play_type qb_kneel qb_spike two_point_attempt extra_point_attempt qb_dropback qb_scramble pass_attempt sack receiver_player_id complete_pass field_goal_attempt down fixed_drive fixed_drive_result drive_play_count drive_time_of_possession drive_inside20 drive_ended_with_score drive_start_transition drive_end_transition drive_start_yard_line drive_end_yard_line drive_play_id_started drive_play_id_ended qtr game_half game_seconds_remaining yardline_100 total_home_score total_away_score posteam_score defteam_score posteam_score_post defteam_score_post touchdown td_team field_goal_result extra_point_result two_point_conv_result safety return_touchdown sp epa""".split()
DRIVE_FIELDS="""fixed_drive_result drive_play_count drive_time_of_possession drive_inside20 drive_ended_with_score drive_start_transition drive_end_transition drive_start_yard_line drive_end_yard_line drive_play_id_started drive_play_id_ended""".split()

def scoring_ledger(p):
    p=p.copy()
    home=p.posteam.eq(p.home_team)&p.defteam.eq(p.away_team)
    away=p.posteam.eq(p.away_team)&p.defteam.eq(p.home_team)
    mapped=home|away
    # Offensive and defensive post-minus-pre increments are team-relative.
    op=p.posteam_score_post-p.posteam_score
    dp=p.defteam_score_post-p.defteam_score
    p["home_delta"]=op.where(home,dp.where(away))
    p["away_delta"]=dp.where(home,op.where(away))
    p["mapped_score_state"]=mapped&p.home_delta.notna()&p.away_delta.notna()
    p["scoring_event"]=p.home_delta.fillna(0).ne(0)|p.away_delta.fillna(0).ne(0)
    p["unknown_score_flag"]=p.sp.eq(1)&~p.mapped_score_state
    p["negative_delta"]=p.home_delta.lt(0)|p.away_delta.lt(0)
    return p

def audit_drives(raw,schedule):
    p=raw.loc[raw.season_type.eq("REG")&raw.game_id.isin(schedule.game_id)].copy()
    if p.duplicated(["game_id","play_id"]).any():raise ValueError("Duplicate play keys")
    p=scoring_ledger(p).sort_values(["game_id","play_id"])
    score=p.groupby("game_id").agg(home_event_points=("home_delta","sum"),away_event_points=("away_delta","sum"),
       unknown_score_flags=("unknown_score_flag","sum"),negative_deltas=("negative_delta","sum")).reset_index()
    score=schedule[["game_id","season","week","home_score","away_score"]].merge(score,on="game_id",how="left",validate="one_to_one")
    score["reconciled"]=score.home_score.eq(score.home_event_points)&score.away_score.eq(score.away_event_points)&score.negative_deltas.eq(0)&score.unknown_score_flags.eq(0)
    p["scrimmage"]=play_masks(p)["scrimmage"]
    p["valid_epa"]=p.scrimmage&p.epa.notna()
    p["scrim_epa"]=p.epa.where(p.valid_epa)
    p["off_td"]=p.scrimmage&p.touchdown.eq(1)&p.td_team.eq(p.posteam)
    p["off_fg"]=p.field_goal_attempt.eq(1)&p.field_goal_result.eq("made")
    p["off_core_points"]=6*p.off_td.astype(int)+3*p.off_fg.astype(int)
    # Restrict drive facts to possessions with a legal scrimmage, punt, or
    # field-goal snap. Keep conversion/kickoff/return scoring in event ledger.
    legal=p.scrimmage|p.play_type.isin(["punt","field_goal","qb_kneel","qb_spike"])
    keys=["game_id","fixed_drive"]
    starts=p.loc[legal&p.fixed_drive.notna()&p.posteam.notna()].groupby(keys,sort=False).head(1)
    d=p.loc[p.fixed_drive.notna()].merge(starts[keys],on=keys,how="inner",validate="many_to_one")
    on=d.loc[d.scrimmage|d.play_type.isin(["punt","field_goal","qb_kneel","qb_spike"])]
    team_count=on.groupby(keys).posteam.nunique().rename("offense_team_count")
    agg=on.groupby(keys).agg(team=("posteam","first"),opponent_team=("defteam","first"),season=("season","first"),week=("week","first"),
      snaps=("scrimmage","sum"),epa_sum=("scrim_epa","sum"),epa_n=("valid_epa","sum"),
      core_offensive_points=("off_core_points","sum"),offensive_td=("off_td","sum"),made_fg=("off_fg","sum"),
      first_field_position=("yardline_100","first"),first_qtr=("qtr","first"),last_qtr=("qtr","last")).join(team_count)
    repeated=d.groupby(keys)
    distinct=repeated[DRIVE_FIELDS].nunique(dropna=True)
    vals=repeated[DRIVE_FIELDS].first()
    agg=agg.join(vals)
    for field in DRIVE_FIELDS:agg[field+"_conflict"]=distinct[field].gt(1)
    agg["metadata_conflict"]=distinct.gt(1).any(axis=1)
    agg["eligible_drive"]=agg.offense_team_count.eq(1)&~agg.metadata_conflict&agg.fixed_drive_result.notna()
    # Drive TOP is a repeated terminal attribute, parse once, don't sum per play.
    parts=agg.drive_time_of_possession.astype("string").str.extract(r"^(\d+):(\d{2})$")
    mins=pd.to_numeric(parts[0],errors="coerce");secs=pd.to_numeric(parts[1],errors="coerce")
    agg["reported_top_seconds"]=(60*mins+secs).where(secs.lt(60))
    agg=normalize_teams(agg.reset_index())
    r={"games":len(score),"event_score_reconciled":int(score.reconciled.sum()),
       "unreconciled_games":int((~score.reconciled).sum()),
       "unknown_score_flags":int(score.unknown_score_flags.sum()),"negative_deltas":int(score.negative_deltas.sum()),
       "candidate_drives":len(agg),"eligible_drives":int(agg.eligible_drive.sum()),
       "mixed_offense_drives":int(agg.offense_team_count.ne(1).sum()),
       "metadata_conflicts":int(agg.metadata_conflict.sum()),
       "scrimmage_missing_drive_id":int((p.scrimmage&p.fixed_drive.isna()).sum()),
       "top_known_drives":int(agg.reported_top_seconds.notna().sum()),
       "outcomes":{str(k):int(v) for k,v in agg.fixed_drive_result.fillna("<missing>").value_counts().items()},
       "metadata_conflicts_by_field":{c:int(distinct[c].gt(1).sum()) for c in DRIVE_FIELDS}}
    return agg,score,r

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--start",type=int,default=2014);ap.add_argument("--end",type=int,required=True)
    ap.add_argument("--output-dir",default="reports/drive_audit");a=ap.parse_args()
    out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True);configure_cache(Path(".nfl_cache"));reports=[]
    for y in range(a.start,a.end+1):
        s=normalize_schedule(load_nflverse_schedules([y]).to_pandas())
        s=s.loc[s.game_type.eq("REG")&s.home_score.notna()&s.away_score.notna()]
        p=nfl.load_pbp([y]).select(COLS).to_pandas()
        d,score,r=audit_drives(p,s);r["season"]=y
        d.to_parquet(out/f"drive_candidates_{y}.parquet",index=False)
        # Quarantine ambiguous drives explicitly rather than silently deleting
        # them or accepting first-value metadata as truth.
        d.loc[~d.eligible_drive].to_csv(out/f"drive_quarantine_{y}.csv",index=False)
        p=p.loc[p.season_type.eq("REG")&p.game_id.isin(s.game_id)].copy()
        events=scoring_ledger(p)
        events=events.loc[events.scoring_event|events.unknown_score_flag|events.negative_delta,
            ["game_id","play_id","season","week","fixed_drive","qtr","game_seconds_remaining",
             "home_team","away_team","posteam","defteam","play_type","home_delta","away_delta",
             "mapped_score_state","unknown_score_flag","negative_delta","touchdown","td_team",
             "field_goal_result","extra_point_result","two_point_conv_result","safety","return_touchdown"]]
        events.to_parquet(out/f"scoring_events_{y}.parquet",index=False)
        # Validate ordering of actual score events separately from drive labels.
        # Each event has its own scoring side; no assignment based merely on possession.
        if events.duplicated(["game_id","play_id"]).any():
            raise ValueError("Duplicate scoring event keys")
        r["scoring_events"]=len(events)
        r["quarantined_drives"]=int((~d.eligible_drive).sum())
        score.to_csv(out/f"scoring_reconciliation_{y}.csv",index=False)
        reports.append(r);print("DRIVE_AUDIT",json.dumps(r),flush=True)
    (out/"drive_audit.json").write_text(json.dumps({"seasons":reports,"status":"research_only",
       "definitions":["Candidate possessions with legal scrimmage or kick/punt snap; not yet validated official drives.",
       "Core offensive points include TDs and made FGs only; conversions, safeties, returns and defensive scores remain in the separate scoring event ledger.",
       "Unknown and conflicting drive fields flagged rather than repaired. Score discrepancies require review before using drive data in a simulator."]},indent=2)+"\n")
    if any(r["unreconciled_games"] for r in reports):
        raise RuntimeError("Scoring-event reconciliation failed; inspect exported discrepancy tables")
if __name__=="__main__":main()
