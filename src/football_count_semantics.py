"""Investigate count definitions empirically; don't force reference agreement.
Compare candidate masks and isolate discrepancies by explicit football event.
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

COLS="""game_id play_id season week season_type posteam defteam play_type qb_kneel qb_spike qb_scramble pass_attempt rush_attempt sack complete_pass aborted_play pass rush play_deleted penalty two_point_attempt extra_point_attempt passing_yards rushing_yards receiving_yards lateral_reception lateral_receiver_player_id lateral_receiving_yards lateral_rush lateral_rusher_player_id lateral_rushing_yards passer_player_id receiver_player_id rusher_player_id""".split()
KEY=["game_id","team"]
def candidates(p):
    p=normalize_teams(p.rename(columns={"posteam":"team","defteam":"opponent_team"}))
    p=p.loc[p.team.notna()].copy()
    legal=p.play_type.isin(["pass","run","qb_kneel","qb_spike"])
    attempt=legal&p.pass_attempt.eq(1)&~p.sack.eq(1)
    carry=legal&p.rush_attempt.eq(1)
    # Alternatives specified before checking the reference. Definitions
    # may differ between sources; no automatic promotion of best mask.
    conversion=p.two_point_attempt.eq(1)|p.extra_point_attempt.eq(1)
    variants={
        "attempt_all_legal":attempt,
        "attempt_no_conversion":attempt&~conversion,
        "attempt_no_spike":attempt&~p.qb_spike.eq(1),
        "attempt_pass_type_only":attempt&p.play_type.eq("pass"),
        "attempt_no_aborted":attempt&~p.aborted_play.eq(1),
        "attempt_no_spike_no_aborted":attempt&~p.qb_spike.eq(1)&~p.aborted_play.eq(1),
        "carry_all_legal":carry,
        "carry_no_conversion":carry&~conversion,
        "carry_no_aborted":carry&~p.aborted_play.eq(1),
        "carry_no_kneel":carry&~p.qb_kneel.eq(1),
        "carry_identified_rusher":carry&p.rusher_player_id.notna(),
        "carry_no_deleted":carry&~p.play_deleted.eq(1),
        "carry_source_rush_plus_scramble_kneel":legal&(p.rush.eq(1)|p.qb_scramble.eq(1)|p.qb_kneel.eq(1)),
    }
    for name,v in variants.items():p[name]=v.astype(int)
    p["conversion_attempt_count"]=(attempt&conversion).astype(int)
    p["conversion_carry_count"]=(carry&conversion).astype(int)
    p["spike_count"]=(attempt&p.qb_spike.eq(1)).astype(int)
    p["aborted_carry_count"]=(carry&p.aborted_play.eq(1)).astype(int)
    p["aborted_attempt_count"]=(attempt&p.aborted_play.eq(1)).astype(int)
    p["carry_penalty_count"]=(carry&p.penalty.eq(1)).astype(int)
    p["lateral_receiving_extra"]=pd.to_numeric(p.lateral_receiving_yards,errors="coerce").where(p.lateral_reception.eq(1))
    p["lateral_rushing_extra"]=pd.to_numeric(p.lateral_rushing_yards,errors="coerce").where(p.lateral_rush.eq(1))
    team=p.groupby(KEY)[list(variants)+["conversion_attempt_count","conversion_carry_count","spike_count","aborted_carry_count","aborted_attempt_count","carry_penalty_count"]].sum().reset_index()
    return p,team,list(variants)

def compare(p,team,variants,ref):
    z=team.merge(ref[KEY+["attempts","carries"]],on=KEY,validate="one_to_one")
    if len(z)!=len(ref) or len(z)!=len(team):raise ValueError("Team key mismatch")
    rows=[]
    for c in variants:
        target="attempts" if c.startswith("attempt") else "carries"
        d=z[c]-z[target]
        rows.append({"variant":c,"games":len(z),"mismatch":int(d.ne(0).sum()),"signed_difference":int(d.sum()),"absolute_difference":int(d.abs().sum())})
    z["attempt_diff"]=z.attempt_all_legal-z.attempts
    z["carry_diff"]=z.carry_all_legal-z.carries
    detail=z.loc[z.attempt_diff.ne(0)|z.carry_diff.ne(0)]
    x=p.merge(detail[KEY+["attempt_diff","carry_diff"]],on=KEY,how="inner",validate="many_to_one")
    diagnostic=x.loc[x.two_point_attempt.eq(1)|x.extra_point_attempt.eq(1)|x.qb_spike.eq(1)|x.aborted_play.eq(1)|x.play_deleted.eq(1)|x.lateral_reception.eq(1)|x.lateral_rush.eq(1)]
    return rows,detail,diagnostic

def main():
    a=argparse.ArgumentParser();a.add_argument("--start",type=int,default=2014);a.add_argument("--end",type=int,required=True);a.add_argument("--output-dir",default="reports/count_semantics");a=a.parse_args()
    out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True);configure_cache(Path(".nfl_cache"));rows=[]
    for y in range(a.start,a.end+1):
        s=normalize_schedule(load_nflverse_schedules([y]).to_pandas())
        ids=s.loc[s.game_type.eq("REG")&s.home_score.notna()&s.away_score.notna(),"game_id"]
        p=nfl.load_pbp([y]).select(COLS).to_pandas();p=p.loc[p.game_id.isin(ids)&p.season_type.eq("REG")]
        ref=nfl.load_team_stats([y]).to_pandas();ref=normalize_teams(ref.loc[ref.game_id.isin(ids)])
        p,t,v=candidates(p);r,d,x=compare(p,t,v,ref)
        for item in r:item["season"]=y
        rows+=r;d.to_csv(out/f"team_discrepancies_{y}.csv",index=False);x.to_parquet(out/f"diagnostic_plays_{y}.parquet",index=False)
        summary={"season":y,"variants":r,"attempt_discrepancies_equal_spikes":int((d.attempt_diff.ne(0)&d.attempt_diff.eq(d.spike_count)).sum()),
                 "attempt_discrepancies_equal_conversions":int((d.attempt_diff.ne(0)&d.attempt_diff.eq(d.conversion_attempt_count)).sum()),
                 "carry_discrepancies_equal_conversions":int((d.carry_diff.ne(0)&d.carry_diff.eq(d.conversion_carry_count)).sum()),
                 "carry_discrepancies_equal_aborted":int((d.carry_diff.ne(0)&d.carry_diff.eq(d.aborted_carry_count)).sum()),
                 "lateral_receiving_yards_total":float(p.lateral_receiving_extra.sum()),"lateral_rushing_yards_total":float(p.lateral_rushing_extra.sum())}
        print("COUNT_SEMANTICS",json.dumps(summary),flush=True)
    pd.DataFrame(rows).to_csv(out/"mask_comparison.csv",index=False)
    print("COUNT_TOTALS",pd.DataFrame(rows).groupby("variant")[["games","mismatch","signed_difference","absolute_difference"]].sum().reset_index().to_json(orient="records"),flush=True)
if __name__=="__main__":main()
