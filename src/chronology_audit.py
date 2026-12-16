"""Audit chronological exposure in the weekly rating models (research only).

Scheduled kickoff is not actual completion or vendor publication time.
The delay scenarios below are sensitivity assumptions, never certified as-of data.
"""
from pathlib import Path
import hashlib
import json
import unittest
import numpy as np
import pandas as pd
from schedule_loader import load_nflverse_schedules
from nfl_edge import normalize_schedule, configure_cache

KEY = ["game_id", "season", "week", "gameday", "gametime", "home_team", "away_team"]
DELAYS = (0, 4, 6, 24, 48)

def kickoff_utc(s):
    dates = pd.to_datetime(s.gameday, errors="coerce").dt.strftime("%Y-%m-%d")
    clock = s.gametime.astype("string").str.strip()
    valid = clock.str.fullmatch(r"(?:[01]?\d|2[0-3]):[0-5]\d(?::[0-5]\d)?").fillna(False)
    clock = clock.where(valid).str.slice(0, 5) # source convention HH:MM Eastern
    # Normalize one-digit hours without shifting minutes.
    clock = clock.str.zfill(5)
    naive = pd.to_datetime(dates + " " + clock, format="%Y-%m-%d %H:%M", errors="coerce")
    return naive.dt.tz_localize("America/New_York", ambiguous="NaT", nonexistent="NaT").dt.tz_convert("UTC")

def audit(s, scope):
    s = s.copy()
    if s.game_id.duplicated().any():
        raise ValueError("Duplicate game IDs")
    s["kickoff"] = kickoff_utc(s)
    if s.kickoff.isna().any():
        raise ValueError("Missing or invalid kickoff: " + str(s.loc[s.kickoff.isna(), "game_id"].tolist()))
    rows = []
    for (year, week), current in s.groupby(["season", "week"], sort=True):
        earlier = s.loc[(s.season < year) | ((s.season == year) & (s.week < week))]
        for r in current.itertuples(index=False):
            if earlier.empty:
                continue
            for delay in DELAYS:
                late = earlier.loc[earlier.kickoff + pd.Timedelta(hours=delay) >= r.kickoff]
                if not late.empty:
                    for p in late.itertuples(index=False):
                        rows.append(dict(scope=scope, season=int(year), week=int(week),
                            game_id=r.game_id, prior_game_id=p.game_id, prior_week=int(p.week),
                            kickoff=r.kickoff.isoformat(), prior_kickoff=p.kickoff.isoformat(),
                            delay_hours=delay, shared_team=bool({r.home_team,r.away_team}&{p.home_team,p.away_team}),
                            kickoff_gap_hours=(r.kickoff-p.kickoff).total_seconds()/3600))
    columns = ["scope","season","week","game_id","prior_game_id","prior_week","kickoff",
               "prior_kickoff","delay_hours","shared_team","kickoff_gap_hours"]
    return pd.DataFrame(rows, columns=columns)

def summarize(s, rows, scope):
    out=[]
    for year,g in s.groupby("season"):
        for delay in DELAYS:
            z=rows.loc[rows.season.eq(year)&rows.delay_hours.eq(delay)]
            out.append(dict(scope=scope,season=int(year),delay_hours=delay,games=len(g),
                exposed_games=int(z.game_id.nunique()),exposed_pairs=len(z),
                shared_team_games=int(z.loc[z.shared_team.astype(bool),"game_id"].nunique())))
    return out

def chronological_elo(s, delay_hours=6):
    """Schedule-only final-score Elo, updating strictly before forecast cutoff.
    This is a delay scenario, not a claim of historical vendor availability.
    """
    s=s.copy()
    s["kickoff"]=kickoff_utc(s)
    if s.kickoff.isna().any() or s.game_id.duplicated().any():
        raise ValueError("Invalid schedule")
    s=s.sort_values(["kickoff","game_id"])
    ratings={}; pending=[]; rows=[]; previous=None
    def rating(t): return ratings.get(t,1500.)
    def apply(entries):
        for _,_,home,away,change in sorted(entries):
            ratings[home]=rating(home)+change
            ratings[away]=rating(away)-change
    for k,g in s.groupby("kickoff",sort=True):
        ready=[p for p in pending if p[0]<k]
        pending=[p for p in pending if p[0]>=k]
        apply(ready)
        year=int(g.season.iloc[0])
        if g.season.nunique()!=1: raise ValueError("Mixed seasons at kickoff")
        if year!=previous:
            if pending: raise ValueError("Prior season results still pending")
            ratings={t:1500+.67*(v-1500) for t,v in ratings.items()}
            previous=year
        for r in g.itertuples(index=False):
            h,a=rating(r.home_team),rating(r.away_team)
            adv=0 if str(r.location).lower()=="neutral" else 55
            diff=h-a+adv
            prob=1/(1+10**(-diff/400))
            result=1 if r.home_score>r.away_score else 0 if r.home_score<r.away_score else .5
            rows.append(dict(game_id=r.game_id,elo_home=h,elo_away=a,elo_diff=diff))
            pending.append((k+pd.Timedelta(hours=delay_hours),r.game_id,r.home_team,r.away_team,20*(result-prob)))
    return pd.DataFrame(rows)

class TestAudit(unittest.TestCase):
    def fixture(self):
        return pd.DataFrame([
            ["a",2020,1,"2020-09-15","20:00","A","B",24,10,"Home"],
            ["b",2020,2,"2020-09-14","20:00","C","D",10,24,"Home"],
            ["c",2020,2,"2020-09-15","20:00","E","F",10,24,"Home"],
            ["d",2020,2,"2020-09-16","01:00","A","C",10,24,"Home"],
        ],columns=KEY+["home_score","away_score","location"])
    def test_postponed_and_same_kickoff(self):
        x=audit(self.fixture(),"fixture")
        self.assertEqual(set(x.loc[x.delay_hours.eq(0),"game_id"]),{"b","c"})
        self.assertEqual(set(x.loc[x.delay_hours.eq(6),"game_id"]),{"b","c","d"})
        self.assertEqual(x.loc[x.game_id.eq("d")&x.delay_hours.eq(6),"shared_team"].tolist(),[True])
    def test_elo_no_future_result(self):
        s=self.fixture()
        first=chronological_elo(s,6).set_index("game_id")
        s.loc[s.game_id.eq("a"),"home_score"]=0
        second=chronological_elo(s,6).set_index("game_id")
        pd.testing.assert_frame_equal(first,second)
        self.assertEqual(first.loc["d","elo_home"],1500.)
    def test_invalid_time(self):
        s=self.fixture();s.loc[0,"gametime"]="TBD"
        with self.assertRaises(ValueError): audit(s,"fixture")

def main():
    from long_game_benchmark import elo_features
    out=Path("reports/chronology_audit");out.mkdir(parents=True,exist_ok=True)
    configure_cache(Path(".nfl_cache"))
    s=normalize_schedule(load_nflverse_schedules(list(range(2010,2027))).to_pandas())
    s=s.loc[s.game_type.eq("REG")&s.home_score.notna()&s.away_score.notna()&
            (s.season.lt(2026)|s.week.lt(15))].copy()
    # Preserve the retrieved schedule, not a historical point-in-time vintage.
    raw=out/"retrieved_schedule.parquet";s.to_parquet(raw,index=False)
    panel=pd.read_parquet("reports/long_game_benchmark/panel.parquet")
    if panel.game_id.duplicated().any() or not set(panel.game_id)<=set(s.game_id):
        raise ValueError("Panel coverage or IDs differ from source schedule")
    p=s.loc[s.game_id.isin(panel.game_id)].copy()
    summaries=[];pairs=[]
    for scope,data in (("weekly_elo_schedule",s),("weekly_kalman_panel",p)):
        x=audit(data,scope);pairs.append(x);summaries.extend(summarize(data,x,scope))
    exposure=pd.concat(pairs,ignore_index=True)
    exposure.to_csv(out/"exposed_pairs.csv",index=False)
    pd.DataFrame(summaries).to_csv(out/"annual_exposure.csv",index=False)
    # Compare Elo feature changes on identical games, not forecast accuracy.
    w=elo_features(s)[["game_id","elo_diff"]].rename(columns={"elo_diff":"weekly"})
    for delay in (4,6,24):
        q=chronological_elo(s,delay)[["game_id","elo_diff"]].rename(columns={"elo_diff":"chronological_"+str(delay)})
        w=w.merge(q,on="game_id",validate="one_to_one")
    w=w.merge(s[["game_id","season","week"]],on="game_id",validate="one_to_one")
    w.to_csv(out/"elo_feature_comparison.csv",index=False)
    impact=[]
    for year,g in w.groupby("season"):
        for delay in (4,6,24):
            delta=(g["chronological_"+str(delay)]-g.weekly).abs()
            impact.append(dict(season=int(year),delay_hours=delay,games=len(g),
                changed_games=int((delta>1e-8).sum()),mean_abs_elo_delta=float(delta.mean()),
                max_abs_elo_delta=float(delta.max())))
    report=dict(schedule_games=len(s),panel_games=len(p),
        retrieved_schedule_sha256=hashlib.sha256(raw.read_bytes()).hexdigest(),
        retrieved_at_utc=pd.Timestamp.now(tz="UTC").isoformat(),
        exposure=summaries,elo_impact=impact,
        limitations=["Kickoff is scheduled Eastern time, not independently verified actual kickoff.",
        "Delays are assumptions; 0h identifies simultaneous or later scheduled kickoff exposure, positive delays include possible unfinished or unpublished games.",
        "Week-batch exposure reflects potential dependency, not proof of measured forecast leakage or actual publication.",
        "Chronological Elo also changes within-week updates; impact is not attributable solely to leakage.",
        "No historical source vintages, confirmed finish timestamps, or retrospective forecast accuracy claims."])
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("CHRONOLOGY_REPORT",json.dumps(report),flush=True)

if __name__=="__main__":
    import sys
    if "--self-test" in sys.argv: unittest.main(argv=[sys.argv[0]])
    else: main()
