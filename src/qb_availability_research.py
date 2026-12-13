"""Historical timestamp-qualified QB candidate research.

Depth-chart dt is the source load timestamp; injury date_modified is the
source update timestamp. Neither establishes that every historical revision
is retained. Do not use current-week roster status without an as-of timestamp.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import nflreadpy as nfl
from data_contract import normalize_teams,kickoff_utc
from nfl_edge import configure_cache,normalize_schedule
from schedule_loader import load_nflverse_schedules

def prepare_depth(d):
    required={"team","dt","pos_rank","pos_abb","gsis_id"}
    if required-set(d):
        raise ValueError(f"Timestamped depth schema unavailable: {sorted(required-set(d))}; observed={sorted(d.columns)}")
    d=normalize_teams(d.copy())
    d["dt"]=pd.to_datetime(d.dt,utc=True,errors="coerce",format="mixed")
    d["pos_rank"]=pd.to_numeric(d.pos_rank,errors="coerce")
    return d.loc[d.pos_abb.eq("QB")&d.dt.notna()&d.pos_rank.notna()&d.gsis_id.notna()].copy()

def prepare_injuries(i):
    i=normalize_teams(i.copy())
    i["date_modified"]=pd.to_datetime(i.date_modified,utc=True,errors="coerce",format="mixed")
    i["report_status"]=i.report_status.astype("string").str.strip().str.upper()
    return i.loc[i.date_modified.notna()&i.gsis_id.notna()].copy()

def select_candidates(depth,inj,team,week,cutoff,max_age_days=7):
    """Use latest available chart as of cutoff, not future chart or actual participation."""
    d=depth.loc[depth.team.eq(team)&depth.dt.le(cutoff)]
    if d.empty:return [],"no_prior_chart"
    t=d.dt.max()
    if cutoff-t>pd.Timedelta(days=max_age_days):return [],"stale_chart"
    d=d.loc[d.dt.eq(t)].sort_values(["pos_rank","gsis_id"]).drop_duplicates("gsis_id")
    i=inj.loc[inj.team.eq(team)&inj.week.eq(week)&inj.date_modified.le(cutoff)].copy()
    if "season_type" in i:i=i.loc[i.season_type.eq("REG")]
    # Conflicting statuses at the same latest timestamp remain unknown.
    i=i.loc[i.date_modified.eq(i.groupby("gsis_id").date_modified.transform("max"))]
    ambiguous=i.groupby("gsis_id").report_status.nunique(dropna=False)
    i=i.loc[~i.gsis_id.isin(ambiguous.index[ambiguous.gt(1)])].drop_duplicates("gsis_id")
    status=i.set_index("gsis_id").report_status.to_dict()
    out=[]
    for r in d.itertuples(index=False):
        st=status.get(r.gsis_id,"UNKNOWN")
        if pd.isna(st) or not st:st="UNKNOWN"
        if st in ("OUT","DOUBTFUL"):continue
        out.append({"id":str(r.gsis_id),"rank":int(r.pos_rank),"status":str(st),"chart_dt":t.isoformat()})
    # Ties are ambiguous, not an arbitrary confirmed first-string designation.
    if out and sum(x["rank"]==out[0]["rank"] for x in out)>1:return out,"ambiguous_rank"
    return out,"ok" if out else "no_eligible_candidate"

def scenarios(panel,schedule,depth,inj):
    s=schedule.copy();s["kickoff"]=kickoff_utc(s)
    p=panel.merge(s[["game_id","kickoff"]],on="game_id",validate="many_to_one")
    rows=[]
    for r in p.itertuples(index=False):
        for hours in (24,1):
            row={"game_id":r.game_id,"team":r.team,"season":int(r.season),"week":int(r.week),
                "hours_before_kickoff":hours,"actual_qb":r.actual_qb,"proxy_qb":r.proxy_qb,"changed":r.changed}
            if pd.isna(r.kickoff):
                row.update(status="missing_kickoff",top_qb=None,candidate_ids=[],top_status="UNKNOWN",injury_source_available=bool(len(inj)))
            else:
                c,st=select_candidates(depth,inj,r.team,r.week,r.kickoff-pd.Timedelta(hours=hours))
                row.update(status=st,top_qb=c[0]["id"] if c and st=="ok" else None,candidate_ids=[x["id"] for x in c[:2]],top_status=c[0]["status"] if c and st=="ok" else "UNKNOWN",injury_source_available=bool(len(inj)))
            rows.append(row)
    return pd.DataFrame(rows)

def summary(x):
    rows=[]
    for (year,hours),g in x.groupby(["season","hours_before_kickoff"]):
        known=g.actual_qb.notna()
        for group,z in [("all",g.loc[known]),("changed",g.loc[known&g.changed])]:
            q=z.loc[z.top_qb.notna()&z.proxy_qb.notna()]
            a=z.loc[z.top_qb.notna()]
            rows.append({"season":int(year),"hours":int(hours),"group":group,"known_actual":len(z),"depth_covered":len(a),
                "depth_top_correct":int(a.top_qb.eq(a.actual_qb).sum()),"depth_top2_correct":int(sum(r.actual_qb in r.candidate_ids for r in z.itertuples(index=False))),
                "matched_previous_proxy":len(q),"matched_depth_correct":int(q.top_qb.eq(q.actual_qb).sum()),"matched_previous_correct":int(q.proxy_qb.eq(q.actual_qb).sum()),
                "unknown_top_injury_status":int(a.top_status.eq("UNKNOWN").sum()),"status_counts":z.status.value_counts().to_dict()})
    return rows

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--end",type=int,required=True);ap.add_argument("--panel",default="reports/qb_matchup_research/qb_scenario_panel.parquet");ap.add_argument("--output-dir",default="reports/qb_availability");a=ap.parse_args()
    configure_cache(Path(".nfl_cache"));out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True)
    panel=pd.read_parquet(a.panel);frames=[];coverage=[]
    for year in range(2023,a.end+1):
        s=normalize_schedule(load_nflverse_schedules([year]).to_pandas());s=s.loc[s.game_type.eq("REG")&s.home_score.notna()&s.away_score.notna()]
        raw_depth=nfl.load_depth_charts([year]).to_pandas()
        depth_error=None
        try:d=prepare_depth(raw_depth)
        except ValueError as e:
            depth_error=str(e)
            d=pd.DataFrame({"team":pd.Series(dtype=str),"dt":pd.Series(dtype="datetime64[ns, UTC]"),"pos_rank":pd.Series(dtype=float),"gsis_id":pd.Series(dtype=str)})
        err=None
        try:i=prepare_injuries(nfl.load_injuries([year]).to_pandas())
        except Exception as e:
            err=str(e)[:200];i=pd.DataFrame({"team":pd.Series(dtype=str),"week":pd.Series(dtype=int),"gsis_id":pd.Series(dtype=str),"date_modified":pd.Series(dtype="datetime64[ns, UTC]"),"report_status":pd.Series(dtype=str)})
        z=scenarios(panel.loc[panel.season.eq(year)],s,d,i)
        if depth_error:z["status"]="timestamped_depth_schema_unavailable"
        frames.append(z)
        coverage.append({"season":year,"depth_rows":len(d),"raw_depth_rows":len(raw_depth),"depth_error":depth_error,"depth_columns":list(raw_depth.columns),"injury_rows":len(i),"injury_error":err})
    print("QB_ASOF_COVERAGE",json.dumps(coverage),flush=True)
    x=pd.concat(frames,ignore_index=True);r=summary(x)
    x.to_parquet(out/"asof_candidates.parquet",index=False)
    pd.DataFrame(r).to_csv(out/"accuracy.csv",index=False)
    (out/"report.json").write_text(json.dumps({"results":r,"coverage":coverage,"limitations":["Actual dominant QB is a retrospective >=60% proxy, not official starter; misses may be in-game changes.","Depth dt is load time, injury date_modified is update time; retained historical revisions may be incomplete. This is timestamp-qualified retrospective research, not an archived live feed.","Weekly rosters not used: no verified observation timestamp. Unknown injury status is not healthy.","Exclude future, stale (>7d) and ambiguous top-ranked charts; no invented candidate probabilities.","Candidate availability is not verified starting status. No production promotion."]},indent=2)+"\n")
    print("QB_ASOF_RESULTS",json.dumps(r),flush=True)
if __name__=="__main__":main()
