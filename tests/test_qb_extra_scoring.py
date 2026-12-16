import unittest
import numpy as np
import pandas as pd
from qb_extra_scoring import capacity,Pools,interval_calibration
class QBExtraTests(unittest.TestCase):
    def test_capacity(self):
        np.testing.assert_array_equal(capacity([30,10],[20,10]),[10,0])
        with self.assertRaises(ValueError):capacity([2],[3])
        with self.assertRaises(ValueError):capacity([2.5],[1])
    def test_event_draws_conserve_slots(self):
        h=pd.DataFrame({"identified_completion":[False]*3,"scramble":[1,0,0],"interception":[0,1,0],"scramble_yards":[8,0,0],"extra_points":[.8,-2,0],"team":["A"]*3,"opponent_team":["B"]*3,"actor_id":["q"]*3,"game_id":["g"]*3,"gameday":pd.to_datetime(["2025-01-01"]*3)})
        p=Pools(h)
        a=p.sample("A","B","q",15,np.random.default_rng(1),True)
        self.assertLessEqual(a[0]+a[1],15)
        self.assertAlmostEqual(a[3],.1*a[2]-2*a[1])
    def test_calibration_cutoff(self):
        x=pd.DataFrame({"variant":["base"]*101,"season":[2025]*100+[2026],"actual":[4.]*101,"partial_actual":[4.]*101,"mean":[0.]*101,"sd":[2.]*101})
        a=interval_calibration(x)
        x.loc[100,"actual"]=1000.
        b=interval_calibration(x)
        self.assertEqual(a[0]["scale_multiplier"],b[0]["scale_multiplier"])
        self.assertEqual(b[0]["coverage80"],0.)
if __name__=="__main__":unittest.main()
