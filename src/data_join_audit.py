"""Data discovery only: validate source keys and profile field availability.
Never write to production outputs or train a model.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import pandas as pd
import numpy as np
import nflreadpy as nfl
from nfl_edge import configure_cache,normalize_schedule
from schedule_loader import load_nflverse_schedules
from data_contract import normalize_teams

def key_rows(df,keys):
    missing=set(keys)-set(df)
    if missing: raise ValueError(f"Missing join keys {missing}")
    x=df[keys].copy()
    valid=x.notna().all(axis=1)
    for c in keys:
        x[c]=x[c].astype("string")
        if "play_id" in c or c=="espn":
            x[c]=x[c].str.replace(r"\.0$","",regex=True)
    return x.loc[valid],int((~valid).sum())

def audit_join(left,right,keys):
    a,am=key_rows(left,keys);b,bm=key_rows(right,keys)
    dup_a=int(a.duplicated().sum());dup_b=int(b.duplicated().sum())
    both=a.drop_duplicates().merge(b.drop_duplicates(),how="outer",on=keys,indicator=True,validate="one_to_one")
    counts=both._merge.value_counts()
    matched=int(counts.get("both",0));left_only=int(counts.get("left_only",0));right_only=int(counts.get("right_only",0))
    return {"left_rows":len(left),"right_rows":len(right),"left_null_keys":am,"right_null_keys":bm,
            "left_duplicate_keys":dup_a,"right_duplicate_keys":dup_b,"matched_keys":matched,
            "left_only_keys":left_only,"right_only_keys":right_only,
            "left_match_rate":round(matched/max(1,matched+left_only),5)}

def play_masks(p):
    # Conversions are separate scoring opportunities, not ordinary downs or
    # official pass/rush attempts. Require the fields in real source loaders.
    conversion=p.two_point_attempt.eq(1).fillna(False)|p.extra_point_attempt.eq(1).fillna(False)
    scrim=p.play_type.isin(["pass","run"]) & ~p.qb_kneel.eq(1) & ~p.qb_spike.eq(1) & ~conversion
    drop=scrim & (p.qb_dropback.eq(1)|p.play_type.eq("pass")|p.qb_scramble.eq(1))
    attempt=scrim&p.pass_attempt.eq(1)&~p.sack.eq(1)
    target=attempt&p.receiver_player_id.notna()
    return {"all":pd.Series(True,index=p.index),"scrimmage":scrim,"dropback":drop,"pass_attempt":attempt,
            "target":target,"completion":attempt&p.complete_pass.eq(1),"designed_rush":scrim&~drop,
            "third_down":scrim&p.down.eq(3),"fourth_down":scrim&p.down.eq(4),"field_goal":p.field_goal_attempt.eq(1)}

PBP_FIELDS={
    "epa":"scrimmage","qb_epa":"dropback","air_yards":"target","pass_location":"target","pass_length":"target",
    "cp":"pass_attempt","cpoe":"pass_attempt","yards_after_catch":"completion","xyac_mean_yardage":"completion",
    "run_location":"designed_rush","run_gap":"designed_rush","qb_hit":"dropback","sack":"dropback",
    "pass_oe":"scrimmage","xpass":"scrimmage","shotgun":"scrimmage","no_huddle":"scrimmage",
    "play_clock":"scrimmage","end_clock_time":"scrimmage","third_down_converted":"third_down",
    "fourth_down_converted":"fourth_down","kick_distance":"field_goal","field_goal_result":"field_goal"}
FTN_FIELDS={"is_motion":"scrimmage","is_play_action":"dropback","is_screen_pass":"pass_attempt","is_rpo":"scrimmage",
            "n_defense_box":"scrimmage","n_blitzers":"dropback","n_pass_rushers":"dropback","read_thrown":"pass_attempt",
            "is_drop":"target","is_catchable_ball":"target","is_qb_fault_sack":"dropback","qb_location":"scrimmage"}
PART_FIELDS={"offense_formation":"scrimmage","offense_personnel":"scrimmage","defense_personnel":"scrimmage",
             "offense_players":"scrimmage","defense_players":"scrimmage","time_to_throw":"pass_attempt",
             "was_pressure":"dropback","route":"target","defense_man_zone_type":"dropback","defense_coverage_type":"dropback",
             "ngs_air_yards":"target"}

def coverage(p,fields,source,year):
    masks=play_masks(p);rows=[]
    for field,pop in fields.items():
        mask=masks[pop];n=int(mask.sum());s=p.loc[mask,field] if field in p else pd.Series(dtype=float)
        known=s.dropna()
        row={"source":source,"season":year,"field":field,"population":pop,"eligible":n,"observed":len(known),
             "coverage":round(len(known)/n,4) if n else None,"distinct":int(known.nunique()),
             "example_values":[str(v)[:100] for v in known.drop_duplicates().head(4)]}
        rows.append(row)
    return rows

def supplement(p,other,play_key,fields,source,year):
    o=other.rename(columns={"nflverse_game_id":"game_id",play_key:"play_id"}).copy()
    keys=["game_id","play_id"];report=audit_join(p,o,keys)
    for c in keys:
        p=p.copy();p[c]=p[c].astype("string").str.replace(r"\.0$","",regex=True)
        o[c]=o[c].astype("string").str.replace(r"\.0$","",regex=True)
    # Ambiguous supplemental keys are quarantined, not arbitrarily deduplicated.
    o=o.loc[o[keys].notna().all(axis=1)]
    o=o.loc[~o.duplicated(keys,keep=False),keys+[c for c in fields if c in o]]
    p=p.merge(o,on=keys,how="left",validate="one_to_one",suffixes=("","_supp"))
    return report,coverage(p,fields,source,year)

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--years",nargs="+",type=int,default=[2022,2023,2024,2025,2026])
    ap.add_argument("--output-dir",default="reports/data_inventory");a=ap.parse_args()
    out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True);configure_cache(Path(".nfl_cache"))
    reports=[];fields=[]
    for year in a.years:
        p=nfl.load_pbp([year]).to_pandas();p=p.loc[p.season_type.eq("REG")].copy()
        if p.duplicated(["game_id","play_id"]).any():raise ValueError("Duplicate PBP keys")
        s=normalize_schedule(load_nflverse_schedules([year]).to_pandas());s=s.loc[s.game_type.eq("REG")]
        final=s.loc[s.home_score.notna()&s.away_score.notna()]
        score=p.groupby("game_id")[["total_home_score","total_away_score"]].max().reset_index()
        z=final[["game_id","home_score","away_score"]].merge(score,on="game_id",how="left",validate="one_to_one")
        mismatch=z.loc[~(z.home_score.eq(z.total_home_score)&z.away_score.eq(z.total_away_score))]
        r={"season":year,"pbp_records":len(p),"completed_games":len(final),"score_mismatches":len(mismatch),
           "score_mismatch_ids":mismatch.game_id.tolist(),"game_join":audit_join(final,p[["game_id"]].drop_duplicates(),["game_id"])}
        fields+=coverage(p,PBP_FIELDS,"pbp",year)
        for src,loader,k,cols in [("ftn_charting","load_ftn_charting","nflverse_play_id",FTN_FIELDS),
                                  ("participation","load_participation","play_id",PART_FIELDS)]:
            try:
                other=getattr(nfl,loader)([year]).to_pandas()
                # Avoid duplicate column names when participation already calls the key play_id.
                j,c=supplement(p,other,k,cols,src,year);r[src]=j;fields+=c
            except Exception as e:r[src]={"status":"unavailable_or_failed","error":str(e)[:400]}
        reports.append(r);print("JOIN_AUDIT",json.dumps(r),flush=True)
        for f in fields:
            if f["season"]==year:print("FIELD_COVERAGE",json.dumps(f),flush=True)
    pd.DataFrame(fields).to_csv(out/"conditional_coverage.csv",index=False)
    (out/"join_audit.json").write_text(json.dumps(reports,indent=2)+"\n")
    if any(r["score_mismatches"] or r["game_join"]["left_only_keys"] for r in reports):
        raise RuntimeError("PBP versus schedule reconciliation requires review")
if __name__=="__main__":main()
