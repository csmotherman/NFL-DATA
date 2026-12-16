"""Versioned, denominator-preserving team/game and player/game football facts.

Historical descriptive layer only. Raw source fields are not automatically
predictors. Null observations remain unknown; ratios are never averaged
without their numerators and denominators.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import nflreadpy as nfl
from data_contract import normalize_teams
from football_roles import assign_qb
from data_join_audit import play_masks,audit_join
from nfl_edge import configure_cache,normalize_schedule
from schedule_loader import load_nflverse_schedules

VERSION="1.2.0"
KEYS=["game_id","season","week","team","opponent_team"]
CORE="""game_id play_id season week season_type posteam defteam play_type qb_kneel qb_spike two_point_attempt extra_point_attempt qb_dropback qb_scramble pass_attempt sack receiver_player_id passer_player_id rusher_player_id complete_pass field_goal_attempt epa qb_epa yards_gained air_yards yards_after_catch xyac_mean_yardage cp cpoe pass_location run_location run_gap down ydstogo yardline_100 score_differential half_seconds_remaining shotgun no_huddle qb_hit interception fumble_lost pass_oe xpass third_down_converted fourth_down_converted field_goal_result kick_distance""".split()
FTN="""is_motion is_play_action is_screen_pass is_rpo n_defense_box n_blitzers n_pass_rushers read_thrown is_drop is_catchable_ball is_interception_worthy is_qb_fault_sack qb_location""".split()

def numeric(series):
    v=pd.to_numeric(series,errors="coerce").astype(float)
    return v.where(np.isfinite(v))

def load_charting(p,year):
    if year<2022:return p,{"status":"not_available_for_era"}
    try:
        f=nfl.load_ftn_charting([year]).to_pandas().rename(columns={"nflverse_game_id":"game_id","nflverse_play_id":"play_id"})
        keys=["game_id","play_id"]
        if not set(keys+FTN).issubset(f):raise ValueError("FTN schema incomplete")
        audit=audit_join(p,f,keys)
        f=f[keys+FTN].copy()
        for k in keys:
            p[k]=p[k].astype("string").str.replace(r"\.0$","",regex=True)
            f[k]=f[k].astype("string").str.replace(r"\.0$","",regex=True)
        f=f.loc[f[keys].notna().all(axis=1)]
        f=f.loc[~f.duplicated(keys,keep=False)]
        return p.merge(f,on=keys,how="left",validate="one_to_one"),audit
    except Exception as e:
        return p,{"status":"unavailable_or_failed","error":str(e)[:400]}

def features(p):
    missing=set(CORE)-set(p)
    if missing:raise ValueError(f"Missing source columns: {sorted(missing)}")
    if p.duplicated(["game_id","play_id"]).any():raise ValueError("Duplicate play keys")
    p=normalize_teams(p.rename(columns={"posteam":"team","defteam":"opponent_team"}))
    p=p.loc[p.team.notna()&p.opponent_team.notna()].copy()
    m=play_masks(p)
    p["qb_actor_id"],p["qb_actor_conflict"]=assign_qb(p)
    def val(c):return numeric(p[c])
    def flag(c):
        v=val(c);return v.where(v.isin([0,1]))
    def cmp(c,fn):
        v=val(c);return fn(v).astype(float).where(v.notna())
    def split(mask,label):return mask.fillna(False),label
    depth=val("air_yards");distance=val("ydstogo");lead=val("score_differential")
    neutral=lead.abs().le(7)&val("half_seconds_remaining").gt(120)
    rows=[]
    def emit(metric,pop,values,mask=None,label="all",role="team"):
        eligible=m[pop] if mask is None else (m[pop]&mask)
        eligible=eligible.fillna(False)
        ks=KEYS.copy()
        if role!="team":
            pid={"qb":"qb_actor_id","receiver":"receiver_player_id","rusher":"rusher_player_id"}[role]
            eligible &= p[pid].notna()
            ks+=[pid]
        if not eligible.any():return
        a=p.loc[eligible,ks].copy()
        a["value"]=values.loc[eligible]
        a["valid"]=a.value.notna().astype(int)
        g=a.groupby(ks,observed=True,dropna=False).agg(eligible=("valid","size"),denominator=("valid","sum"),numerator=("value",lambda s:s.sum(min_count=1))).reset_index()
        if role!="team":g=g.rename(columns={pid:"player_id"})
        else:g["player_id"]=None
        g["metric"]=metric;g["split"]=label;g["role"]=role
        g["value"]=g.numerator/g.denominator.replace(0,np.nan)
        g["coverage"]=g.denominator/g.eligible
        rows.append(g)
    # Each rate retains the exact observed denominator. No null-to-zero coercion.
    specs=[
        ("epa_per_play","scrimmage",val("epa")),("success_rate","scrimmage",cmp("epa",lambda x:x>0)),
        ("dropback_rate","scrimmage",m["dropback"].astype(float)),
        ("dropback_epa","dropback",val("epa")),("qb_epa","dropback",val("qb_epa")),
        ("dropback_yards","dropback",val("yards_gained")),
        ("completion_rate","pass_attempt",flag("complete_pass")),("cpoe_pp","pass_attempt",val("cpoe")),
        ("completion_probability","pass_attempt",val("cp")),("air_yards","target",depth),
        ("yac","completion",val("yards_after_catch")),
        ("yac_over_expected","completion",val("yards_after_catch")-val("xyac_mean_yardage")),
        ("sack_rate","dropback",flag("sack")),("qb_hit_rate","dropback",flag("qb_hit")),
        ("interception_rate","pass_attempt",flag("interception")),
        ("fumble_lost_rate","scrimmage",flag("fumble_lost")),
        ("designed_rush_epa","designed_rush",val("epa")),("designed_rush_yards","designed_rush",val("yards_gained")),
        ("explosive_dropback","dropback",cmp("yards_gained",lambda x:x>=20)),
        ("explosive_rush","designed_rush",cmp("yards_gained",lambda x:x>=10)),
        ("proe_pp","scrimmage",val("pass_oe")),("expected_dropback_rate","scrimmage",val("xpass")),
        ("shotgun_rate","scrimmage",flag("shotgun")),("no_huddle_rate","scrimmage",flag("no_huddle")),
        ("third_down_conversion","third_down",flag("third_down_converted")),
        ("fourth_down_conversion","fourth_down",flag("fourth_down_converted")),
        ("field_goal_success","field_goal",p.field_goal_result.eq("made").astype(float).where(p.field_goal_result.notna()))]
    for metric,pop,value in specs:emit(metric,pop,value)
    for label,mask in [("neutral",neutral),("trailing_8plus",lead.lt(-7)),("leading_8plus",lead.gt(7)),
                       ("early_down",p.down.isin([1,2])),("red_zone",val("yardline_100").le(20)),
                       ("third_short",p.down.eq(3)&distance.le(3)),("third_long",p.down.eq(3)&distance.ge(7))]:
        emit("epa_per_play","scrimmage",val("epa"),mask,label)
        emit("dropback_rate","scrimmage",m["dropback"].astype(float),mask,label)
        emit("dropback_epa","dropback",val("epa"),mask,label)
        emit("designed_rush_epa","designed_rush",val("epa"),mask,label)
    for label,mask in [("behind_los",depth.lt(0)),("short_0_9",depth.between(0,9)),("medium_10_19",depth.between(10,19)),("deep_20plus",depth.ge(20))]:
        emit("target_share","target",mask.astype(float).where(depth.notna()),label=label)
        emit("target_epa","target",val("epa"),mask,label)
        for direction in ("left","middle","right"):
            dmask=mask&p.pass_location.eq(direction)
            emit("target_epa","target",val("epa"),dmask,label+"_"+direction)
    for direction in ("left","middle","right"):
        emit("rush_direction_share","designed_rush",p.run_location.eq(direction).astype(float).where(p.run_location.notna()),label=direction)
        emit("designed_rush_epa","designed_rush",val("epa"),p.run_location.eq(direction),direction)
        for gap in ("guard","tackle","end"):
            emit("designed_rush_epa","designed_rush",val("epa"),p.run_location.eq(direction)&p.run_gap.eq(gap),direction+"_"+gap)
    for metric,pop,v in specs:
        if pop in ("dropback","pass_attempt","target") and metric!="air_yards":emit(metric,pop,v,role="qb")
    emit("scramble_rate","dropback",flag("qb_scramble"),role="qb")
    emit("air_yards","target",depth,role="qb")
    for label,mask in [("third_long",p.down.eq(3)&distance.ge(7)),("red_zone",val("yardline_100").le(20)),("neutral",neutral)]:
        emit("qb_epa","dropback",val("qb_epa"),mask,label,role="qb")
    for metric,pop,v in [("target_epa","target",val("epa")),("air_yards","target",depth),
                          ("yac","completion",val("yards_after_catch")),("completion_rate","target",flag("complete_pass"))]:
        emit(metric,pop,v,role="receiver")
    emit("designed_rush_epa","designed_rush",val("epa"),role="rusher")
    emit("designed_rush_yards","designed_rush",val("yards_gained"),role="rusher")
    for c,pop in [("is_motion","scrimmage"),("is_play_action","dropback"),("is_screen_pass","pass_attempt"),
                  ("is_rpo","scrimmage"),("is_drop","target"),("is_catchable_ball","target"),
                  ("is_interception_worthy","pass_attempt"),("is_qb_fault_sack","dropback")]:
        if c in p:
            v=flag(c);emit(c+"_rate",pop,v)
            if c in ("is_motion","is_play_action","is_screen_pass","is_rpo"):
                for b in (0,1):emit("epa_per_play",pop,val("epa"),v.eq(b),c+"_"+str(b))
    for c,pop in [("n_defense_box","scrimmage"),("n_blitzers","dropback"),("n_pass_rushers","dropback")]:
        if c in p:emit(c+"_mean",pop,val(c))
    if "n_blitzers" in p:
        b=val("n_blitzers");emit("blitz_rate","dropback",b.gt(0).astype(float).where(b.notna()))
        for label,mask in [("blitz",b.gt(0)),("no_blitz",b.eq(0))]:
            emit("dropback_epa","dropback",val("epa"),mask,label)
            emit("qb_epa","dropback",val("qb_epa"),mask,label,role="qb")
            emit("sack_rate","dropback",flag("sack"),mask,label)
    out=pd.concat(rows,ignore_index=True)
    out["version"]=VERSION
    if out.duplicated(KEYS+["role","player_id","metric","split"]).any():raise ValueError("Duplicate metric fact")
    if (out.denominator.gt(out.eligible)|out.denominator.lt(0)).any():raise ValueError("Invalid denominators")
    return out

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--start",type=int,default=2014);ap.add_argument("--end",type=int,required=True)
    ap.add_argument("--output-dir",default="reports/football_facts");a=ap.parse_args()
    out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True);configure_cache(Path(".nfl_cache"))
    reports=[]
    for year in range(a.start,a.end+1):
        s=normalize_schedule(load_nflverse_schedules([year]).to_pandas())
        s=s.loc[s.game_type.eq("REG")&s.home_score.notna()&s.away_score.notna()]
        p=nfl.load_pbp([year]).select(CORE).to_pandas()
        p=p.loc[p.season_type.eq("REG")&p.game_id.isin(s.game_id)]
        p,chart=load_charting(p,year)
        f=features(p)
        masks=play_masks(p);actor,conflict=assign_qb(p)
        db=masks["dropback"]&p.posteam.notna()&p.defteam.notna()
        role_audit={"dropbacks":int(db.sum()),"qb_actor_known":int((db&actor.notna()).sum()),"qb_actor_conflicts":int((db&conflict).sum())}
        actual=int(f.loc[f.role.eq("qb")&f.metric.eq("dropback_epa")&f.split.eq("all"),"eligible"].sum())
        if actual!=role_audit["qb_actor_known"]:raise ValueError("QB role denominator mismatch")
        expected=pd.concat([s[["game_id","home_team"]].rename(columns={"home_team":"team"}),s[["game_id","away_team"]].rename(columns={"away_team":"team"})])
        seen=f.loc[f.role.eq("team")&f.metric.eq("epa_per_play")&f.split.eq("all"),["game_id","team"]]
        j=audit_join(expected,seen,["game_id","team"])
        if j["left_only_keys"] or j["right_only_keys"] or j["right_duplicate_keys"]:raise ValueError(f"Team fact coverage mismatch {j}")
        f.to_parquet(out/f"facts_{year}.parquet",index=False)
        r={"season":year,"games":len(s),"raw_rows":len(p),"fact_rows":len(f),"metric_names":f.metric.nunique(),
           "metric_split_role_combinations":len(f[["metric","split","role"]].drop_duplicates()),"charting":chart,"team_keys":j,"qb_attribution":role_audit}
        reports.append(r);print("FACT_AUDIT",json.dumps(r),flush=True)
    (out/"fact_audit.json").write_text(json.dumps({"version":VERSION,"years":reports},indent=2)+"\n")
if __name__=="__main__":main()
