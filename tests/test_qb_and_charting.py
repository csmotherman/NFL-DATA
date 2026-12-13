import unittest
import pandas as pd
import numpy as np
from qb_matchup_research import assign_qb,prior,profile,METRICS
from football_charting_drift import standardize,STRATA
class PersonnelTests(unittest.TestCase):
    def test_scramble_attribution(self):
        p=pd.DataFrame({"passer_player_id":["A",None,"A",None],"rusher_player_id":[None,"B","B","C"],"qb_scramble":[0,1,1,0]})
        q,c=assign_qb(p)
        self.assertEqual(q.iloc[0],"A");self.assertEqual(q.iloc[1],"B")
        self.assertTrue(pd.isna(q.iloc[2]));self.assertTrue(pd.isna(q.iloc[3]))
        self.assertEqual(c.sum(),1)
    def test_prior_excludes_current_week(self):
        x=pd.DataFrame({"game_id":["a","b","c"],"season":[2025]*3,"week":[1,2,3],"gameday":pd.to_datetime(["2025-09-01","2025-09-08","2025-09-15"])})
        for m in METRICS:x[m+"_sum"]=[10,20,999];x[m+"_n"]=40
        self.assertAlmostEqual(profile(prior(x,2025,3,pd.Timestamp("2025-09-15")),"a_")["a_epa"],.375)
    def test_standardized_rates(self):
        rows=[]
        for y in (2023,2024):
            for i in range(40):
                z={k:"a" for k in STRATA};z.update(season=y,heavy=float(i<20 if y==2023 else i<10));rows.append(z)
        r=standardize(pd.DataFrame(rows))
        self.assertAlmostEqual(r[1]["standardized_heavy_rate"],.25)
        self.assertEqual(r[1]["base_weight_coverage"],1.)
if __name__=="__main__":unittest.main()
