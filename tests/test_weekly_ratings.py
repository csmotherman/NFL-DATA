import copy
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from publish_weekly_ratings import (TEAMS, build_weekly_history, publish_weekly_history,
                                    cumulative_rows, observed_rates)
from team_ratings import build_adjusted_epa_table


def fixture():
    teams = sorted(TEAMS)
    schedule, games = [], []
    for week in (1, 2, 3):
        home = teams[::2]
        away = teams[1::2]
        if week > 1:
            away = away[week-1:] + away[:week-1]
        for i, (h, a) in enumerate(zip(home, away)):
            # Week 2: two byes, one game awaiting stats and one not yet final.
            if week == 2 and i == 0:
                continue
            gid = f"2026_{week:02}_{a}_{h}"
            final = not (week == 2 and i == 1)
            schedule.append(dict(season=2026,game_type="REG",week=week,game_id=gid,
                                 home_team=h,away_team=a,home_score=27 if final else None,away_score=17 if final else None))
            if not final or (week == 2 and i == 2):
                continue
            for side,(team,opp) in enumerate([(h,a),(a,h)]):
                games.append(dict(season=2026,week=week,game_id=gid,team=team,opponent_team=opp,
                                  off_plays=60+side,off_pass_rate=.6,
                                  off_pass_epa_db=(i-7)/40+week/25-side/10,
                                  off_rush_epa_att=(7-i)/55+week/50-side/20))
    return pd.DataFrame(games),pd.DataFrame(schedule)


class WeeklyRatingsTests(unittest.TestCase):
    def test_real_cutoffs_and_single_week_formulas(self):
        games,schedule=fixture()
        history=build_weekly_history(games,schedule,2026)
        w1,w2,w3=history["weeks"]
        self.assertEqual((w1["ratedGames"],w2["ratedGames"],w3["ratedGames"]),(16,13,16))
        self.assertEqual((w2["scheduledGames"],w2["finalGames"]),(15,14))
        status=[r["status"] for r in w2["weekly"]]
        self.assertEqual(status.count("bye"),2)
        self.assertEqual(status.count("not_played"),2)
        self.assertEqual(status.count("pending_stats"),2)
        self.assertEqual(status.count("played"),26)
        self.assertFalse(w1["weeklyOpponentAdjusted"])
        self.assertTrue(w2["weeklyOpponentAdjusted"])
        self.assertEqual(w3["cumulative"],cumulative_rows(build_adjusted_epa_table(games,2026)))
        prior=build_adjusted_epa_table(games[games.week==1],2026).set_index("team")
        r=next(x for x in w2["weekly"] if x["status"]=="played")
        self.assertAlmostEqual(r["offense"],100*(r["rawOff"]-prior.loc[r["opponent"],"adj_def_epa_per_play_allowed"]))
        self.assertAlmostEqual(r["defense"],100*(prior.loc[r["opponent"],"adj_off_epa_per_play"]-r["rawDef"]))
        self.assertAlmostEqual(r["overall"],r["offense"]+r["defense"])

    def test_future_games_cannot_change_historical_snapshots(self):
        games,schedule=fixture()
        original=build_weekly_history(games,schedule,2026)["weeks"]
        changed=games.copy()
        changed.loc[changed.week==3,"off_pass_epa_db"]+=1.5
        new=build_weekly_history(changed,schedule,2026)["weeks"]
        self.assertEqual(original[:2],new[:2])
        self.assertNotEqual(original[2],new[2])

    def test_inclusive_ranges_refit_only_selected_actual_games(self):
        games, schedule = fixture()
        history = build_weekly_history(games, schedule, 2026)
        self.assertEqual(len(history["ranges"]), 6)
        for period in history["ranges"]:
            lo, hi = period["startWeek"], period["endWeek"]
            sample = games[games.week.between(lo, hi)]
            self.assertEqual(period["ratings"], cumulative_rows(build_adjusted_epa_table(sample, 2026)))
            self.assertEqual(period["ratedGames"], sample.game_id.nunique())
            self.assertEqual(sum(r["games"] for r in period["ratings"]), 2 * period["ratedGames"])
        only_two = next(r for r in history["ranges"] if r["startWeek"] == r["endWeek"] == 2)
        self.assertEqual(sum(r["games"] == 0 for r in only_two["ratings"]), 6)
        changed = games.copy()
        changed.loc[changed.week.isin([1, 3]), "off_pass_epa_db"] += 10
        rebuilt = build_weekly_history(changed, schedule, 2026)
        self.assertEqual(only_two, next(r for r in rebuilt["ranges"] if r["startWeek"] == r["endWeek"] == 2))

    def test_reject_duplicate_or_unpaired_rows(self):
        games,schedule=fixture()
        with self.assertRaisesRegex(ValueError,"duplicate"):
            build_weekly_history(pd.concat([games,games.iloc[:1]]),schedule,2026)
        with self.assertRaisesRegex(ValueError,"reconciliation"):
            build_weekly_history(games.iloc[1:],schedule,2026)

    def test_published_coverage_never_regresses(self):
        games,schedule=fixture()
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"ratings.json"
            first=publish_weekly_history(games,schedule,2026,path)
            self.assertEqual(first,publish_weekly_history(games,schedule,2026,path))
            with self.assertRaisesRegex(ValueError,"regressed"):
                publish_weekly_history(games[games.week<=2],schedule,2026,path)

    def test_first_week_partial_unplayed_teams_are_not_ranked(self):
        games,schedule=fixture()
        partial=games[games.week.eq(1)].iloc[:8]
        history=build_weekly_history(partial,schedule,2026)
        w=history["weeks"][0]
        self.assertEqual(w["ratedGames"],4)
        self.assertEqual(sum(r["games"]==0 for r in w["cumulative"]),24)
        self.assertTrue(all("overall" not in r for r in w["cumulative"] if r["games"]==0))

if __name__=="__main__":
    unittest.main()
