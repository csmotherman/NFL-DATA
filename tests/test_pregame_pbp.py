import unittest
import numpy as np
import pandas as pd
from pregame_pbp import adjusted_snapshot,join_play_features,COMPONENTS

def fixture():
    rows=[]
    for week in (1,2,3):
        for team,opp,value in (("A","B",.2),("B","A",-.1)):
            row=dict(game_id=f"g{week}",season=2026,week=week,team=team,opponent_team=opp)
            for comp in COMPONENTS:
                row[f"{comp}_plays"]=30
                row[f"{comp}_epa_per_play"]=value
            rows.append(row)
    return pd.DataFrame(rows)

class TestPregamePBP(unittest.TestCase):
    def test_same_week_and_future_do_not_influence_ratings(self):
        a=fixture()
        baseline=adjusted_snapshot(a,["A","B"],2026,2)
        for c in COMPONENTS:
            a.loc[a.week.ge(2),f"{c}_epa_per_play"]=100.
        changed=adjusted_snapshot(a,["A","B"],2026,2)
        pd.testing.assert_frame_equal(baseline,changed)
    def test_defense_is_epa_allowed(self):
        x=adjusted_snapshot(fixture(),["A","B"],2026,3).set_index("team")
        self.assertGreater(x.loc["A","adj_all_off"],x.loc["B","adj_all_off"])
        self.assertLess(x.loc["A","adj_all_def"],x.loc["B","adj_all_def"])
    def test_missing_history_rejected(self):
        p=fixture()
        with self.assertRaises(ValueError):
            join_play_features(p[["game_id","season","week","team","opponent_team"]],p.iloc[:-1])
    def test_opponent_feature_is_mirrored(self):
        p=fixture()
        x=join_play_features(p[["game_id","season","week","team","opponent_team"]],p)
        self.assertAlmostEqual(x.loc[x.team.eq("A"),"opp_all_epa_per_play"].iloc[0],-.1)

if __name__=="__main__":
    unittest.main()
