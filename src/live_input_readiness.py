"""Live-input readiness gate for PRIME's frozen research models.

Fresh run-scoped source snapshots. No publication or predicted scores.
A source can be missing, delayed or inconsistent; never silently substitute
archived data or infer that a player is healthy from a missing report.
"""
from pathlib import Path
import json,hashlib,time,unittest
import pandas as pd
import numpy as np
import nflreadpy as nfl
from schedule_loader import load_nflverse_schedules
from snapshot_loader import player_stats,team_stats
from nfl_edge import normalize_schedule,configure_cache
from chronology_audit import kickoff_utc
from player_usage_research import prepare,audit_source,player_shares,team_totals,MARKETS,OTHER
from availability_audit import load_reports
from data_contract import normalize_teams

def select(s,now):
    s=s.loc[s.game_type.eq("REG")].copy()
    if s.game_id.duplicated().any() or s.kickoff.isna().any():raise ValueError("Invalid regular-season schedule")
    done=s.home_score.notna()&s.away_score.notna()
    partial=s.home_score.notna()^s.away_score.notna()
    upcoming=s.loc[s.kickoff.gt(now)&~done&~partial].sort_values(["kickoff","game_id"])
    if upcoming.empty or upcoming.kickoff.iloc[0]>now+pd.Timedelta(days=10):
        raise ValueError("No upcoming regular-season matchup in next ten days")
    year,week=map(int,upcoming.iloc[0][["season","week"]])
    target=upcoming.loc[upcoming.season.eq(year)&upcoming.week.eq(week)].copy()
    slate=s.loc[s.season.eq(year)&s.week.eq(week)]
    cutoff=min(now,slate.kickoff.min()-pd.Timedelta(hours=7))
    prior=s.loc[s.season.ge(year-1)&((s.season<year)|(s.season.eq(year)&s.week.lt(week)))].copy()
    released=prior.kickoff+pd.Timedelta(hours=7)<cutoff
    eligible=prior.loc[released&prior.home_score.notna()&prior.away_score.notna()].copy()
    unresolved=prior.loc[released&~(prior.home_score.notna()&prior.away_score.notna())]
    return target,eligible,unresolved,cutoff,year,week

def coverage(raw,s,player=False):
    a=normalize_teams(raw)
    if "season_type" in a:a=a.loc[a.season_type.eq("REG")]
    expected=pd.concat([s[["game_id","home_team"]].rename(columns={"home_team":"team"}),s[["game_id","away_team"]].rename(columns={"away_team":"team"})],ignore_index=True)
    seen=a.loc[a.game_id.isin(s.game_id),["game_id","team"]].dropna().drop_duplicates()
    j=expected.merge(seen,on=["game_id","team"],how="left",indicator=True,validate="one_to_one")
    missing=j.loc[j._merge.ne("both"),["game_id","team"]]
    return missing

def pbp_coverage(s,out):
    need=["game_id","play_id","season_type","qtr","posteam","defteam","qb_dropback","rush_attempt","epa","yards_gained"]
    rows=[];parts=[]
    for yr,g in s.groupby("season"):
        raw=nfl.load_pbp([int(yr)]).select(need).to_pandas()
        raw=raw.loc[raw.game_id.isin(g.game_id)&raw.season_type.eq("REG")].copy()
        if raw.duplicated(["game_id","play_id"]).any():raise ValueError("Duplicate play keys")
        reg=raw.loc[raw.qtr.between(1,4)]
        counts=reg.groupby("game_id").size()
        for gid in g.game_id:
            rows.append(dict(game_id=gid,season=int(yr),regulation_rows=int(counts.get(gid,0))))
        parts.append(raw)
    pd.concat(parts,ignore_index=True).to_parquet(out/"retrieved_pbp_coverage_fields.parquet",index=False)
    return pd.DataFrame(rows)

def candidate_inputs(p,s,totals,target):
    hist_totals=totals.merge(p[["game_id","team","opponent","kickoff"]].drop_duplicates(["game_id","team"]),on=["game_id","team"],validate="one_to_one").sort_values(["kickoff","game_id","team"])
    latest=p.drop_duplicates("player_id",keep="last").set_index("player_id").team.to_dict()
    pos=p.drop_duplicates("player_id",keep="last").set_index("player_id").position.to_dict()
    rows=[]
    for r in target.itertuples(index=False):
        for team,opp in ((r.home_team,r.away_team),(r.away_team,r.home_team)):
            h=p.loc[p.team.eq(team)]
            for metric in MARKETS:
                ids,v=player_shares(h,metric,latest,team)
                # Candidate staging only: retain all historical share variants,
                # do not pass these off as selected boost/availability forecasts.
                total=team_totals(hist_totals,team,opp,metric)
                if not np.isfinite(total):raise ValueError("Missing total prior")
                for pid,j in zip(ids,range(len(ids))):
                    rows.append(dict(game_id=r.game_id,team=team,opponent=opp,player_id=pid,position=pos.get(pid,"UNK"),metric=metric,
                        team_total_prior=total,**{k:float(w[j]) for k,w in v.items()}))
    return pd.DataFrame(rows)

class Tests(unittest.TestCase):
    def test_cutoff(self):
        now=pd.Timestamp("2026-12-17T16:00Z")
        s=pd.DataFrame(dict(game_id=["old","next","started"],game_type=["REG"]*3,season=[2026]*3,week=[14,15,15],
            kickoff=pd.to_datetime(["2026-12-13T18:00Z","2026-12-18T01:00Z","2026-12-17T14:00Z"],utc=True),
            home_score=[20.,np.nan,np.nan],away_score=[10.,np.nan,np.nan]))
        t,h,u,c,y,w=select(s,now)
        self.assertEqual(t.game_id.tolist(),["next"]);self.assertEqual(h.game_id.tolist(),["old"])
        self.assertEqual(c,pd.Timestamp("2026-12-17T07:00Z"))

def main():
    out=Path("reports/live_input_readiness");out.mkdir(parents=True,exist_ok=True)
    configure_cache(Path(".nfl_cache"))
    now=pd.Timestamp.now(tz="UTC")
    years=[now.year-1,now.year] if now.month>=8 else [now.year-2,now.year-1]
    s=normalize_schedule(load_nflverse_schedules(years).to_pandas());s["kickoff"]=kickoff_utc(s)
    s.to_parquet(out/"retrieved_schedule.parquet",index=False)
    target,eligible,unresolved,cutoff,year,week=select(s,now)
    target[["game_id","season","week","home_team","away_team","kickoff"]].to_csv(out/"upcoming_games.csv",index=False)
    eligible.to_parquet(out/"eligible_history.parquet",index=False)
    unresolved[["game_id","season","week","home_team","away_team","kickoff"]].to_csv(out/"unresolved_history.csv",index=False)
    p=player_stats(years).to_pandas();t=team_stats(years).to_pandas()
    p.to_parquet(out/"retrieved_player_stats.parquet",index=False);t.to_parquet(out/"retrieved_team_stats.parquet",index=False)
    pm=coverage(p,eligible,True);tm=coverage(t,eligible)
    pm.to_csv(out/"missing_player_teams.csv",index=False);tm.to_csv(out/"missing_team_boxes.csv",index=False)
    pc=pbp_coverage(eligible,out);pc.to_csv(out/"pbp_coverage.csv",index=False)
    blockers=[]
    if len(unresolved):blockers.append("Earlier scheduled results unresolved")
    if len(pm):blockers.append("Player box coverage missing")
    if len(tm):blockers.append("Team box coverage missing")
    if pc.regulation_rows.eq(0).any():blockers.append("Regulation play coverage missing")
    source_ready=not blockers
    audit=[];candidates=pd.DataFrame()
    if not len(pm) and not len(tm):
        pp=prepare(p,eligible,out);totals,audit=audit_source(pp,t,eligible)
        if any((q["absolute_difference"] or 0)>0 for q in audit):
            blockers.append("Player/team count mismatch");source_ready=False
        else:
            candidates=candidate_inputs(pp,eligible,totals,target)
            candidates.to_parquet(out/"candidate_inputs.parquet",index=False)
    inj,inj_audit=load_reports([year],out)
    reports=inj.loc[inj.season.eq(year)&inj.week.eq(week)&inj.timestamp.le(now)].copy()
    reports=reports.loc[reports.team.isin(set(target.home_team)|set(target.away_team))]
    reports.to_parquet(out/"timestamped_week_reports.parquet",index=False)
    if not len(reports):blockers.append("No usable timestamped current-week injury reports")
    # A roster snapshot is not a certified active lineup.
    roster_audit={}
    try:
        roster=nfl.load_rosters_weekly([year]).to_pandas()
        roster.to_parquet(out/"retrieved_weekly_rosters.parquet",index=False)
        roster_audit=dict(status="retrieved",rows=len(roster),columns=list(roster.columns))
    except Exception as e:
        roster_audit=dict(status="unavailable",error=str(e)[:300])
    blockers.append("Selected live model inference and verified lineup gate not implemented")
    files=sorted(out.glob("*"))
    report=dict(mode="live_input_readiness_only",retrieved_at_utc=now.isoformat(),season=year,week=week,cutoff=cutoff.isoformat(),
        upcoming_games=len(target),eligible_history_games=len(eligible),unresolved_history=len(unresolved),
        missing_player_team_games=len(pm),missing_team_boxes=len(tm),missing_pbp_games=int(pc.regulation_rows.eq(0).sum()),
        source_ready=source_ready,candidate_market_rows=len(candidates),timestamped_week_reports=len(reports),injury_source=inj_audit,
        roster_source=roster_audit,usage_reconciliation=audit,publication_allowed=False,blockers=blockers,
        sha256={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files if f.is_file()},
        limitations=["Fresh retrieval time does not establish vendor publication or injury-status vintage. Seven-hour assumed result release and weekly cutoff retained; no target-week box usage enters candidates.",
        "Schedule status inferred from kickoff and score presence; not independently verified live status. PBP coverage checks presence only, not full score ledger reconciliation.",
        "Historical role candidates are staging inputs, not final model forecasts or certified rosters; unknown availability is not healthy. No production files changed."])
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("LIVE_INPUT_READINESS",json.dumps({k:v for k,v in report.items() if k not in ["sha256","limitations"]}),flush=True)
if __name__=="__main__":
    import sys
    if "--self-test" in sys.argv:unittest.main(argv=[sys.argv[0]])
    else:main()
