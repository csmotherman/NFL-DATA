import unittest
import numpy as np
import pandas as pd
from play_matchup_research import predict,prior_history,STATE
class PlayMatchupTests(unittest.TestCase):
    def test_selection_does_not_use_realized_family(self):
        n=60
        tr=pd.DataFrame({k:["x"]*n for k in STATE})
        tr["team"]="A";tr["opponent_team"]="B";tr["game_id"]="g";tr["gameday"]=pd.Timestamp("2025-09-01")
        tr["dropback"]=[0.,1.]*30;tr["family"]=["designed_run","dropback"]*30
        te=tr.iloc[:2].copy()
        a=predict(tr,te,"dropback",prob=True)
        te["family"]=["dropback","designed_run"];te["dropback"]=[1.,0.]
        b=predict(tr,te,"dropback",prob=True)
        for name,v in a.items():
            np.testing.assert_allclose(v,b[name])
            self.assertTrue(((v>0)&(v<1)).all())
    def test_no_same_week_or_late_prior_game(self):
        x=pd.DataFrame({"season":[2024,2025,2025,2025],"week":[18,1,2,3],"gameday":pd.to_datetime(["2025-01-05","2025-09-01","2025-09-20","2025-09-15"])})
        self.assertEqual(prior_history(x,2025,3,pd.Timestamp("2025-09-15")).index.tolist(),[0,1])
if __name__=="__main__":unittest.main()
