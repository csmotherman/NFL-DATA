import unittest
import numpy as np
import pandas as pd
from redzone_td_research import zone_labels,allocate,weights
class RedzoneTests(unittest.TestCase):
    def test_zone_boundaries(self):
        x=zone_labels(pd.Series([1,5,6,10,11,20,21,100,0,np.nan]))
        self.assertEqual(x.iloc[:8].tolist(),["goal_1_5","goal_1_5","inside_6_10","inside_6_10","inside_11_20","inside_11_20","outside_20","outside_20"])
        self.assertTrue(x.iloc[8:].isna().all())
    def test_conserve_and_prefer_goal_role(self):
        cap=np.array([2,2,0]);u=np.array([.8,.7,.8,.7])
        d=allocate(cap,2,np.array([1.,4.,1.]),u)
        np.testing.assert_array_equal(d,[0,2,0])
        self.assertEqual(d.sum(),2)
        self.assertTrue((d<=cap).all())
        with self.assertRaises(ValueError):allocate(cap,5,np.ones(3),u)
    def test_zero_capacity(self):
        np.testing.assert_array_equal(allocate([0,0],0,np.ones(2),np.array([])),[0,0])
    def test_historical_risk(self):
        h=pd.DataFrame({"role":["designed_rushes"]*100,"capacity":[1]*100,"zone":["goal_1_5"]*50+["outside_20"]*50,"td":[1]*25+[0]*75,"team":["A"]*100,"actor_id":["a"]*50+["b"]*50,"game_id":["g"]*100,"gameday":pd.to_datetime(["2025-01-01"]*100)})
        q=weights(h,"A",["a","b","new"],"designed_rushes")
        self.assertGreater(q["field_risk"][0],q["field_risk"][1])
        self.assertAlmostEqual(q["field_risk"][2],1)
if __name__=="__main__":unittest.main()
