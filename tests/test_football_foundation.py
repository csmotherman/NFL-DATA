import unittest
import pandas as pd
from football_drive_audit import scoring_ledger
from football_adjusted_context import fit_snapshot,snapshots
class FoundationTests(unittest.TestCase):
    def test_defensive_and_offensive_score_deltas(self):
        p=pd.DataFrame([dict(posteam="A",defteam="B",home_team="A",away_team="B",posteam_score=0,defteam_score=0,posteam_score_post=0,defteam_score_post=6,sp=1),dict(posteam="B",defteam="A",home_team="A",away_team="B",posteam_score=6,defteam_score=0,posteam_score_post=7,defteam_score_post=0,sp=1),dict(posteam=None,defteam=None,home_team="A",away_team="B",posteam_score=None,defteam_score=None,posteam_score_post=None,defteam_score_post=None,sp=1)])
        x=scoring_ledger(p)
        self.assertEqual(x.away_delta.sum(),7)
        self.assertEqual(x.home_delta.sum(),0)
        self.assertEqual(x.unknown_score_flag.sum(),1)
    def test_no_future_game_and_defense_direction(self):
        f=pd.DataFrame([dict(game_id="g1",season=2025,week=1,team="A",opponent_team="B",role="team",metric="epa_per_play",split="all",numerator=10,denominator=50),dict(game_id="g1",season=2025,week=1,team="B",opponent_team="A",role="team",metric="epa_per_play",split="all",numerator=-10,denominator=50),dict(game_id="g2",season=2025,week=2,team="A",opponent_team="B",role="team",metric="epa_per_play",split="all",numerator=10000,denominator=50)])
        s=pd.DataFrame([dict(game_id="g1",season=2025,week=1,gameday="2025-09-01"),dict(game_id="g2",season=2025,week=2,gameday="2025-09-08")])
        r=snapshots(f,s)
        self.assertEqual(set(r.week),{2})
        d=r.loc[r.side.eq("defense")].set_index("team")
        self.assertGreater(d.loc["B","adjusted_rate"],d.loc["A","adjusted_rate"])
        self.assertAlmostEqual(d.loc["B","raw_rate"],.2)
if __name__=="__main__":unittest.main()
