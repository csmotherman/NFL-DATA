import unittest
import numpy as np
import pandas as pd
from betting_v2_shadow import audit, CORE, feature_rows, probs, select_weight, implied

class AuditTest(unittest.TestCase):
    def fixture(self):
        sched=pd.DataFrame([dict(game_id="g1",season=2025,week=1,gameday=pd.Timestamp("2025-09-01"),
            home_team="H",away_team="A",home_score=24,away_score=21,result=3,total=45)])
        rows=[]
        for team,opp in [("H","A"),("A","H")]:
            rows.append(dict(game_id="g1",season=2025,week=1,team=team,opponent_team=opp,
                             **{c:1 for c in CORE}))
        return pd.DataFrame(rows),sched
    def test_valid(self):
        s,g=self.fixture()
        self.assertEqual(audit(s,g,"2025-09-02")[2]["matched_team_rows"],2)
    def test_duplicate_missing_mismatch(self):
        s,g=self.fixture()
        for broken in (s.iloc[:1],pd.concat([s,s]),s.assign(opponent_team="X")):
            with self.assertRaises(ValueError):
                audit(broken,g,"2025-09-02")
        with self.assertRaises(ValueError):
            audit(s,g.assign(total=44),"2025-09-02")
        with self.assertRaises(ValueError):
            audit(s.drop(columns=["passing_epa"]),g,"2025-09-02")
    def test_same_day_not_completed(self):
        s,g=self.fixture()
        self.assertEqual(audit(s,g,"2025-09-01")[2]["completed_games"],0)

class FeatureTest(unittest.TestCase):
    def test_cutoff_and_no_self_leakage(self):
        games=[]
        stats=[]
        for week in range(1,7):
            games.append(dict(game_id=f"g{week}",season=2025,week=week,
                gameday=pd.Timestamp("2025-09-01")+pd.Timedelta(weeks=week),
                home_team="H",away_team="A",home_score=20 if week!=5 else np.nan,
                away_score=10 if week!=5 else np.nan,home_rest=7,away_rest=7,
                location="Home",spread_line=2,total_line=40))
            if week!=5:
                for team in ("H","A"):
                    stats.append(dict(game_id=f"g{week}",season=2025,week=week,
                        gameday=games[-1]["gameday"],team=team,metric=week if week<5 else 9999))
        hist,live,_=feature_rows(pd.DataFrame(stats),pd.DataFrame(games),["metric"],2025,5)
        self.assertEqual(hist.loc[hist.week==4,"home_w3_metric"].item(),2)
        self.assertEqual(live.home_w3_metric.item(),3)
        self.assertEqual(live.home_w8_metric.item(),2.5)
    def test_push_and_price(self):
        p=probs(3,3,np.repeat([-1,0,1],100))
        np.testing.assert_allclose(p,[1/3,1/3,1/3])
        self.assertAlmostEqual(implied(pd.Series([-110])).item(),110/210)
    def test_market_fallback(self):
        self.assertEqual(select_weight(pd.DataFrame()),0)
        prior=pd.DataFrame(dict(actual=[3,4],line=[3,4],raw_residual=[7,-5]))
        self.assertEqual(select_weight(prior),0)

if __name__=="__main__":
    unittest.main()
