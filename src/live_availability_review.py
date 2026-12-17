"""Prospective availability evidence audit, not a lineup prediction.

Fetch fresh weekly roster, injury and depth-chart snapshots. Require exact
GSIS ID/team matching; list high-impact discrepancies and unmodeled depth
chart candidates. Do not infer active status or zero fantasy points.
"""
from pathlib import Path
import json,hashlib,unittest
import numpy as np
import pandas as pd
import nflreadpy as nfl
from data_contract import normalize_teams
from prime_live_payload import lookup_evidence,evidence,values
from availability_audit import parse_explicit

ROLES={"QB","RB","WR","TE","FB","HB"}

def load_depth(raw,now,teams):
    need={"team","gsis_id","dt","pos_abb","pos_rank"}
    if not need<=set(raw):raise ValueError("Depth-chart schema missing "+str(sorted(need-set(raw))))
    a=normalize_teams(raw.copy())
    a["explicit_timestamp"]=parse_explicit(a.dt)
    # Date-only/naive values can identify source chart dates, not exact
    # publication times. Compare calendar dates only for these records.
    a["chart_date"]=pd.to_datetime(a.dt,format="mixed",errors="coerce",utc=True)
    ok=a.chart_date.notna()&a.chart_date.le(now)&a.chart_date.ge(now-pd.Timedelta(days=7))
    a=a.loc[ok&a.team.isin(teams)&a.gsis_id.notna()&a.pos_abb.isin(ROLES)].copy()
    a["gsis_id"]=a.gsis_id.astype(str)
    a["pos_rank"]=pd.to_numeric(a.pos_rank,errors="coerce")
    a=a.loc[a.pos_rank.gt(0)&a.pos_rank.eq(np.rint(a.pos_rank))]
    # Latest chart per team and position, not latest date for all positions.
    a=a.loc[a.chart_date.eq(a.groupby(["team","pos_abb"]).chart_date.transform("max"))]
    return a.drop_duplicates(["team","gsis_id","pos_abb","pos_rank","chart_date"])

def audit(slate,depth,roster,inj,year,week,now):
    rd,idict=lookup_evidence(roster,inj,year,week)
    groups={k:g for k,g in depth.groupby(["team","gsis_id"])}
    rows=[];missing=[];teams=set()
    for game in slate:
        if pd.Timestamp(game["kickoff"])<=now:raise ValueError("Cannot attach pregame evidence after kickoff")
        for team in (game["home_team"],game["away_team"]):
            teams.add(team)
            players=[v for v in game["fantasy"] if v["team"]==team]
            ids={v["player_id"] for v in players}
            for p in players:
                k=(team,p["player_id"]);ev=evidence(k,rd,idict)
                d=groups.get(k,pd.DataFrame())
                chart=[] if d.empty else [dict(position=str(v.pos_abb),rank=int(v.pos_rank),chart_date=v.chart_date.isoformat(),explicit_source_timestamp=bool(pd.notna(v.explicit_timestamp))) for v in d.itertuples()]
                flags=list(ev["flags"])
                if not chart:flags.append("NO_RECENT_DEPTH_CHART_MATCH")
                if ev["roster_status"] and "ACT" not in ev["roster_status"]:flags.append("NO_ACTIVE_ROSTER_CODE")
                if "ACT" in ev["roster_status"] and len(ev["roster_status"])>1:flags.append("MIXED_ROSTER_CODES")
                # Source evidence is not a certified inactive list. No
                # automatic override, even for an adverse report.
                urgent=any(x in flags for x in ("OTHER_TEAM_ROSTER_EVIDENCE","CURRENT_WEEK_ROSTER_NOT_MATCHED","ADVERSE_GAME_STATUS_REPORTED","NO_ACTIVE_ROSTER_CODE","CONFLICTING_SOURCE_VALUES"))
                rows.append(dict(game_id=game["game_id"],team=team,player_id=p["player_id"],name=ev["name"] or p["name"],position=p["position"],point_ppr=float(p["point_ppr"]),
                    roster_status=ev["roster_status"],injury_status=ev["injury_report_status"],other_teams=ev["other_roster_teams"],depth_chart=chart,flags=flags,
                    review_priority="HIGH" if urgent and (p["prior_active"] or p["point_ppr"]>=5) else "REVIEW" if urgent else "UNVERIFIED",
                    active_confirmed=False,adjustment_allowed=False))
            for (t,pid),d in groups.items():
                if t!=team or pid in ids or not d.pos_rank.le(2).any():continue
                e=evidence((t,pid),rd,idict)
                missing.append(dict(game_id=game["game_id"],team=t,player_id=pid,name=e["name"],roles=values(d.pos_abb),
                  ranks=sorted(set(int(v) for v in d.pos_rank)),roster_status=e["roster_status"],injury_status=e["injury_report_status"],
                  reason="Top-two depth chart evidence outside prior-usage universe; no forecast invented"))
    return rows,missing,teams

class Tests(unittest.TestCase):
    def test_chart_latest(self):
        d=pd.DataFrame(dict(team=["X"]*3,gsis_id=["old","new","future"],dt=["2026-12-12","2026-12-16","2026-12-19"],pos_abb=["QB"]*3,pos_rank=[1,1,1]))
        x=load_depth(d,pd.Timestamp("2026-12-17T18:00Z"),{"X"})
        self.assertEqual(x.gsis_id.tolist(),["new"])
        self.assertFalse(x.explicit_timestamp.notna().any())

def main():
    root=Path("reports");out=root/"live_availability_review";out.mkdir(parents=True,exist_ok=True)
    payload=root/"prime_live_payload";m=json.loads((payload/"manifest.json").read_text())
    yr,wk=int(m["season"]),int(m["week"])
    slate=[json.loads((payload/v["file"]).read_text()) for v in m["matchups"]]
    now=pd.Timestamp.now(tz="UTC")
    teams={g[k] for g in slate for k in ("home_team","away_team")}
    if any(pd.Timestamp(g["kickoff"])<=now for g in slate):raise ValueError("Pregame slate expired")
    raw=nfl.load_depth_charts([yr]).to_pandas()
    roster=nfl.load_rosters_weekly([yr]).to_pandas()
    inj=nfl.load_injuries(seasons=[yr]).to_pandas()
    retrieved=pd.Timestamp.now(tz="UTC")
    for name,v in (("depth_charts",raw),("weekly_rosters",roster),("injuries",inj)):
        v.to_parquet(out/(name+".parquet"),index=False)
    depth=load_depth(raw,retrieved,teams)
    rows,missing,teams=audit(slate,depth,roster,inj,yr,wk,retrieved)
    if len(rows)!=m["players"]:raise ValueError("Candidate coverage mismatch")
    rows.sort(key=lambda r:(r["review_priority"]!="HIGH",r["review_priority"]!="REVIEW",-r["point_ppr"]))
    missing.sort(key=lambda r:(min(r["ranks"]),r["team"],r["player_id"]))
    report=dict(mode="prospective_availability_review",publication_allowed=False,season=yr,week=wk,retrieved_at=retrieved.isoformat(),
      candidates=len(rows),teams=len(teams),depth_chart_teams=int(depth.team.nunique()),depth_matched=sum(bool(v["depth_chart"]) for v in rows),
      roster_matched=sum("CURRENT_WEEK_ROSTER_NOT_MATCHED" not in v["flags"] for v in rows),
      injury_matched=sum(bool(v["injury_status"]) for v in rows),high_priority=sum(v["review_priority"]=="HIGH" for v in rows),
      outside_candidate_top_two=len(missing),verified_active=0,adjusted_players=0,
      source_rows={"depth_charts":len(raw),"weekly_rosters":len(roster),"injuries":len(inj)},
      sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.glob("*.parquet")},
      limitations=["Depth chart rank and ACT roster code do not establish game-day participation or starter status.",
       "Snapshot retrieval time is recorded prospectively; source publication timestamps and revisions are not independently certified.",
       "No automatic injury adjustments, roster removal, new-player projections or score changes. Require verified explicit status evidence and a separately tested redistribution before changing forecasts."])
    (out/"candidate_review.json").write_text(json.dumps(rows,indent=2,allow_nan=False)+"\n")
    (out/"unmodeled_depth_candidates.json").write_text(json.dumps(missing,indent=2,allow_nan=False)+"\n")
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("LIVE_AVAILABILITY_REVIEW",json.dumps({k:v for k,v in report.items() if k not in ("sha256","limitations")}),flush=True)
    print("HIGH_PRIORITY_REVIEW",json.dumps([v for v in rows if v["review_priority"]=="HIGH"]),flush=True)
    print("UNMODELED_QB_CANDIDATES",json.dumps([v for v in missing if "QB" in v["roles"]]),flush=True)
if __name__=="__main__":
    import sys
    if "--self-test" in sys.argv:unittest.main(argv=[sys.argv[0]])
    else:main()
