import unittest
import numpy as np
import pandas as pd
from player_distribution_calibration import distribution,quantile,crps_sorted,summaries,calibrators,forecasts

class DistributionCalibrationTests(unittest.TestCase):
    def test_weighted_crps_matches_pairwise_definition(self):
        v,w=distribution([10.,0.,5.,5.],[.2,.1,.3,.4])
        for y in (-2.,0.,5.,7.,12.):
            expected=w@abs(v-y)-.5*(w@abs(v[:,None]-v[None,:])@w)
            self.assertAlmostEqual(crps_sorted(v,w,y),expected)
    def test_quantiles_and_strict_thresholds(self):
        v,w=distribution([20.,0.,10.],[.25,.25,.5])
        self.assertEqual(quantile(v,w,.5),10.)
        a=summaries(v,w,10.,np.random.default_rng(1))
        self.assertAlmostEqual(a["prob10"],.25)
        self.assertEqual(a["event10"],0)
        self.assertAlmostEqual(a["brier10"],.0625)
        self.assertEqual(a["covered80"],1)
    def test_calibration_year_guard(self):
        t=pd.DataFrame({"season":[2025]*60,"actual":np.arange(60,dtype=float),"pred":np.arange(60,dtype=float)-1,"direct":np.arange(60,dtype=float)+2,"sd":np.ones(60)})
        c=calibrators(t)
        np.testing.assert_allclose(c["sim_residual"],1.)
        np.testing.assert_allclose(c["direct_residual"],-2.)
        np.testing.assert_allclose(c["sim_scaled"],.5)
        t.loc[0,"season"]=2026
        with self.assertRaises(ValueError):calibrators(t)
    def test_normalized_mixture_and_negative_scores(self):
        c={"direct_residual":np.array([-4.,2.]),"sim_residual":np.array([-3.,1.]),"sim_scaled":np.array([-2.,1.])}
        f=forecasts(np.array([0.,5.]),np.array([.2,.8]),4.,1.,1.,c)
        for a,b in f.values():self.assertAlmostEqual(b.sum(),1.)
        self.assertLess(f["direct_residual"][0].min(),0.)
        np.testing.assert_allclose(f["sim_scaled"][0],[0.,6.])
        with self.assertRaises(ValueError):distribution([0.,1.],[1.,-1.])

if __name__=="__main__":unittest.main()
