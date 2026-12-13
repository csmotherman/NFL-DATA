import unittest
import numpy as np
import pandas as pd
from pregame_player_research import predictions,priors,OTHER
class PregameTests(unittest.TestCase):
    def test_candidate_support_and_conservation(self):
        rows=[]
        for w in range(1,5):
            for actor,n in [("P",20),("Q",10)]:
                rows.append(dict(game_id=f"g{w}",season=2025,week=w,gameday=pd.Timestamp("2025-09-01")+pd.Timedelta(days=w*7),team="A",opponent_team="B",actor_id=actor,opportunities=n,yards=n*4))
        p=pd.DataFrame(rows)
        p.loc[p.week.eq(4),"actor_id"]="NEW"
        p.loc[p.week.eq(4),"yards"]=99999
        h=priors(p,2025,4,pd.Timestamp("2025-09-29"))
        ids,a=predictions(h,"A","B")
        self.assertEqual(ids,["P","Q",OTHER])
        self.assertAlmostEqual(a["factor_player"][0].sum(),30)
        self.assertAlmostEqual(a["factor_player"][1].sum(),120)
        self.assertAlmostEqual(a["recent_per_game"][1].sum(),120)
        self.assertTrue(np.all(a["factor_player"][0]>0))
if __name__=="__main__":unittest.main()
