"""Inventory every actual nflverse field, before choosing model features.

Outputs are compact metadata, not raw play records. Coverage is measured per
season and applicable play population; zero and null are distinguished.
"""
from __future__ import annotations
import argparse,json,hashlib,io
import requests
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
import pandas as pd
import nflreadpy as nfl

DOC_ROOT="https://nflreadr.nflverse.com/articles/dictionary_"
# Explicit interpretations for critical fields. Unknown fields are flagged
# for review, never assumed to be safe features on the strength of a name.
SEMANTICS={
"game_id":("identity","game","stable game key","join_only"),
"play_id":("identity","play","play identifier within game; verify uniqueness with drive","join_only"),
"fixed_drive":("identity","drive","corrected drive identifier","join_only"),
"drive":("identity","drive","source drive identifier","join_only"),
"posteam":("context","play","team in possession before the play","live_state"),
"defteam":("context","play","defending team","live_state"),
"down":("context","play","down before snap","live_state"),
"ydstogo":("context","play","yards required to gain first down","live_state"),
"yardline_100":("context","play","distance to opponent end zone; smaller is nearer","live_state"),
"qtr":("clock","play","quarter number; overtime separate","live_state"),
"game_seconds_remaining":("clock","play","regulation clock remaining","live_state"),
"half_seconds_remaining":("clock","play","clock remaining in half","live_state"),
"score_differential":("context","play","offense score minus defense score before play","live_state"),
"posteam_score":("context","play","offense score before play","live_state"),
"defteam_score":("context","play","defense score before play","live_state"),
"play_type":("play_selection","play","observed action category; not known before snap","outcome_or_label"),
"qb_dropback":("play_selection","play","dropback indicator including scrambles; verify eligible denominator","outcome_or_label"),
"qb_scramble":("rushing","dropback","scramble following a passing play","lagged_only"),
"qb_kneel":("play_selection","play","kneel indicator; separate clock-management behavior","lagged_only"),
"qb_spike":("play_selection","play","spike indicator; separate clock-management behavior","lagged_only"),
"passer_player_id":("personnel","dropback","identified passer, not proof of pregame starter","lagged_only"),
"rusher_player_id":("personnel","rush","identified ball carrier","lagged_only"),
"receiver_player_id":("personnel","target","intended receiver when identified","lagged_only"),
"air_yards":("passing","target","signed target depth in yards","lagged_only"),
"yards_after_catch":("passing","completion","yards gained after catch","lagged_only"),
"pass_location":("passing","target","left/middle/right target area","lagged_only"),
"pass_length":("passing","target","source short/deep classification; not same as custom depth bins","lagged_only"),
"run_location":("rushing","rush","run direction","lagged_only"),
"run_gap":("rushing","rush","charted run gap; conditional coverage","lagged_only"),
"yards_gained":("outcome","scrimmage","recorded play yardage; distinguish net and gross passing","outcome_or_label"),
"epa":("efficiency","scrimmage","expected points change from offense perspective; model-derived","lagged_only"),
"qb_epa":("efficiency","dropback","QB-attributed EPA; differs from total play EPA","lagged_only"),
"ep":("efficiency","play","expected points at play state; model-derived","live_state_model"),
"wp":("efficiency","play","pregame/live win-probability model output, not independent truth","live_state_model"),
"wpa":("efficiency","play","change in win probability following play","lagged_only"),
"cp":("passing","target","model-estimated completion probability","lagged_only"),
"cpoe":("passing","target","completion minus expected completion, percentage-point scale","lagged_only"),
"xyac_mean_yardage":("passing","completion","model-estimated yards after catch; verify population","lagged_only"),
"sack":("pressure","dropback","recorded sack","lagged_only"),
"qb_hit":("pressure","dropback","recorded quarterback hit; not all pressures","lagged_only"),
"complete_pass":("passing","target","completed pass indicator","lagged_only"),
"interception":("turnover","dropback","interception indicator","lagged_only"),
"fumble_lost":("turnover","play","fumble lost indicator","lagged_only"),
"shotgun":("formation","scrimmage","shotgun indicator","lagged_only"),
"no_huddle":("tempo","scrimmage","no-huddle indicator; not necessarily hurry-up","lagged_only"),
"xpass":("play_selection","scrimmage","model-estimated dropback probability","lagged_only"),
"pass_oe":("play_selection","scrimmage","observed passing relative to expectation; check units","lagged_only"),
"third_down_converted":("situational","third_down","third-down conversion indicator","lagged_only"),
"fourth_down_converted":("situational","fourth_down","fourth-down conversion indicator","lagged_only"),
"fixed_drive_result":("drive","drive","terminal drive outcome; repeated across plays","outcome_or_label"),
"drive_play_count":("drive","drive","total plays in drive; repeated final aggregate","outcome_or_label"),
"drive_time_of_possession":("drive","drive","drive possession time; repeated final aggregate","outcome_or_label"),
"drive_start_yard_line":("drive","drive","drive starting field position","lagged_only"),
"drive_end_yard_line":("drive","drive","drive ending field position","outcome_or_label"),
"posteam_score_post":("outcome","play","offense score at end of play","outcome_or_label"),
"defteam_score_post":("outcome","play","defense score at end of play","outcome_or_label"),
"total_home_score":("outcome","play","home scoreboard at start of play","outcome_or_label"),
"total_away_score":("outcome","play","away scoreboard at start of play","outcome_or_label"),
"home_score":("outcome","game","verify source semantics; may contain final score","quarantine"),
"away_score":("outcome","game","verify source semantics; may contain final score","quarantine"),
"spread_line":("market","game","spread with source-specific sign; publication time unknown","quarantine"),
"total_line":("market","game","market total; publication time unknown","quarantine"),
"result":("outcome","game","verify final margin semantics","outcome_or_label"),
"total":("outcome","game","verify final total semantics","outcome_or_label"),
"desc":("text","play","play description includes observed outcomes","lagged_only"),
}
USED_PBP=set("game_id play_id season week season_type posteam defteam play_type epa yards_gained qb_scramble down yardline_100 wp".split())
SOURCES={
"pbp":("load_pbp","play","game_id + play_id (+ drive if required)"),
"ftn_charting":("load_ftn_charting","charted play","nflverse_game_id + nflverse_play_id"),
"participation":("load_participation","play","nflverse_game_id + play_id"),
"schedules":("load_schedules","game","game_id"),
"team_stats":("load_team_stats","team-game","game_id + team"),
"player_stats":("load_player_stats","player-game","game_id + player_id + team"),
"rosters":("load_rosters_weekly","player-team-week","season + week + team + gsis_id"),
"depth_charts":("load_depth_charts","player-position-snapshot","team + gsis_id + dt (2025+)"),
"injuries":("load_injuries","player injury report","season + week + team + gsis_id + report timestamp"),
"snap_counts":("load_snap_counts","player-game","source game and player identifiers; inspect"),
}
def populations(df):
    all_rows=pd.Series(True,index=df.index)
    def col(k,default=None):return df.get(k,pd.Series(default,index=df.index))
    scrim=col("play_type").isin(["pass","run"])
    drop=scrim&(col("play_type").eq("pass")|col("qb_scramble",0).eq(1))
    target=drop&col("receiver_player_id").notna()
    return {"play":all_rows,"game":all_rows,"drive":all_rows,
            "scrimmage":scrim,"dropback":drop,"target":target,
            "completion":target&col("complete_pass",0).eq(1),"rush":scrim&~drop,
            "third_down":scrim&col("down").eq(3),"fourth_down":scrim&col("down").eq(4)}

def official_dictionary(source):
    """Get upstream field definitions, with a fingerprint for reproducibility."""
    name={"player_stats":"playerstats"}.get(source,source)
    url=f"https://raw.githubusercontent.com/nflverse/nflreadr/main/data-raw/dictionary_{name}.csv"
    response=requests.get(url,timeout=30)
    response.raise_for_status()
    table=pd.read_csv(io.BytesIO(response.content))
    table.columns=[str(c).strip().lower() for c in table.columns]
    field=next((c for c in ("field","field_name","variable","column") if c in table),None)
    description=next((c for c in ("description","definition") if c in table),None)
    if field is None or description is None:
        raise ValueError(f"Unknown dictionary format: {list(table.columns)}")
    definitions=table.drop_duplicates(field).set_index(field)[description].fillna("").to_dict()
    return definitions,hashlib.sha256(response.content).hexdigest()

def inspect(df,source,season,definitions=None):
    definitions=definitions or {}
    pops=populations(df) if source=="pbp" else {}
    rows=[]
    for field in df.columns:
        s=df[field]
        category,population,meaning,role=SEMANTICS.get(field,("unreviewed","all_rows","","quarantine")) if source=="pbp" else ("unreviewed","all_rows","","quarantine")
        eligible=pops.get(population,pd.Series(True,index=df.index))
        if population in ("drive","game"):
            # Raw row coverage is not unique-drive/game coverage.
            population=population+"_repeated_rows"
        v=s.loc[eligible]
        known=v.dropna()
        examples=[str(x)[:160] for x in known.drop_duplicates().head(5)]
        finite=None;minimum=None;maximum=None
        if pd.api.types.is_numeric_dtype(s):
            vals=pd.to_numeric(known,errors="coerce").to_numpy(dtype=float)
            good=vals[np.isfinite(vals)]
            finite=int(len(good))
            if len(good):minimum=float(good.min());maximum=float(good.max())
        rows.append(dict(source=source,season=season,field=field,dtype=str(s.dtype),
            category=category,meaning=meaning,source_definition=definitions.get(field,""),model_role=role,applicability=population,
            rows=len(df),non_null=int(s.notna().sum()),eligible_rows=len(v),
            eligible_non_null=int(v.notna().sum()),eligible_coverage=round(float(v.notna().mean()),5) if len(v) else None,
            distinct=int(known.nunique()),zero_count=int(known.eq(0).sum()),
            finite_numeric_count=finite,min=minimum,max=maximum,examples=json.dumps(examples),
            selected_by_existing_pbp_module=source=="pbp" and field in USED_PBP,
            official_dictionary=DOC_ROOT+source+".html"))
    return rows

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--start",type=int,default=2014);p.add_argument("--end",type=int,required=True)
    p.add_argument("--output-dir",default="reports/data_inventory");p.add_argument("--pbp-only",action="store_true")
    a=p.parse_args();out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True)
    from nfl_edge import configure_cache
    configure_cache(Path(".nfl_cache"))
    records=[];audit=[]
    for source,(loader,grain,key) in SOURCES.items():
        if a.pbp_only and source!="pbp":continue
        try:
            definitions,dictionary_sha=official_dictionary(source)
            audit.append({"source":source,"status":"dictionary_loaded","fields":len(definitions),"sha256":dictionary_sha})
        except Exception as exc:
            definitions={}
            audit.append({"source":source,"status":"dictionary_unavailable","error":str(exc)[:500]})
        years=range(a.start,a.end+1) if source=="pbp" else [a.end-1,a.end]
        for season in years:
            if source=="ftn_charting" and season<2022:continue
            try:
                df=getattr(nfl,loader)([season]).to_pandas()
                if "season_type" in df:df=df.loc[df.season_type.eq("REG")]
                if "game_type" in df:df=df.loc[df.game_type.eq("REG")]
                records.extend(inspect(df,source,season,definitions))
                entry={"source":source,"season":season,"rows":len(df),"fields":len(df.columns),
                       "grain":grain,"key_contract":key,"status":"loaded",
                       "fields_with_official_definition":sum(c in definitions for c in df.columns)}
                if source=="pbp":
                    entry["duplicate_game_play_keys"]=int(df.duplicated(["game_id","play_id"]).sum())
                    entry["games"]=int(df.game_id.nunique())
                audit.append(entry);print(entry,flush=True)
                del df
            except Exception as exc:
                entry={"source":source,"season":season,"status":"unavailable_or_failed","error":str(exc)[:500]}
                audit.append(entry);print(entry,flush=True)
    pd.DataFrame(records).to_csv(out/"field_inventory.csv",index=False)
    (out/"source_inventory.json").write_text(json.dumps({"generated_at":datetime.now(timezone.utc).isoformat(),"sources":audit},indent=2)+"\n")
    missing=[r for r in audit if r["source"]=="pbp" and r["status"] not in ("loaded","dictionary_loaded")]
    if missing:raise RuntimeError(f"PBP inventory incomplete: {missing}")
if __name__=="__main__":main()
