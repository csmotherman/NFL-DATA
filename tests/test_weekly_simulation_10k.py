import unittest
import numpy as np
from weekly_simulation_10k import score_summary,weighted_quantile

class WeeklySimulationTests(unittest.TestCase):
    def test_weighted_regulation_outcomes(self):
        a=np.array([[7,3,14,7,60,55,10,9],[3,7,0,10,48,65,8,11],[7,7,7,7,58,58,10,10]],float)
        v=np.array([[35,25,30,25],[28,20,40,25],[30,28,31,27]],float)
        w=np.array([.5,.3,.2])
        z=score_summary(a,v,w)
        self.assertAlmostEqual(z["home_reg_win"],.5)
        self.assertAlmostEqual(z["away_reg_win"],.3)
        self.assertAlmostEqual(z["reg_tie"],.2)
        self.assertAlmostEqual(z["ess"],1/.38)
        self.assertAlmostEqual(z["home_db"]+z["home_run"],z["home_snaps"])
        self.assertAlmostEqual(z["mean_margin"],z["home_score"]-z["away_score"])
        self.assertEqual(z["margin80"],[-14.,11.])
    def test_weighted_quantile(self):
        self.assertEqual(weighted_quantile(np.array([9,2,5]),np.array([.1,.7,.2]),.5),2)
    def test_bad_weights(self):
        with self.assertRaises(ValueError):
            score_summary(np.zeros((2,8)),np.zeros((2,4)),np.array([.7,.7]))
if __name__=="__main__":unittest.main()
