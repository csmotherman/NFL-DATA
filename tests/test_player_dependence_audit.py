import unittest
import numpy as np
import pandas as pd
from player_dependence_audit import pair_metrics,fit_alpha,quantile
class DependenceTests(unittest.TestCase):
    def test_joint_not_product(self):
        x=np.array([0.,10.]);w=np.array([.5,.5])
        a=pair_metrics(x,x,w,10.,10.,5.,5.)
        self.assertAlmostEqual(a["joint"],.5)
        self.assertAlmostEqual(a["independent"],.25)
        self.assertLess(a["joint_multi"],a["ind_multi"])
        self.assertAlmostEqual(a["joint_multi"],a["ind_multi"]+a["multi_cross"]+a["multi_quad"])
    def test_competition(self):
        x=np.array([0.,10.]);w=np.array([.5,.5])
        a=pair_metrics(x,x[::-1],w,10.,0.,5.,5.)
        self.assertEqual(a["joint"],0.)
        self.assertEqual(a["independent"],.25)
        self.assertEqual(fit_alpha(pd.DataFrame([a])),1.)
    def test_quantile_weights(self):
        self.assertEqual(quantile(np.array([2.,5.,10.]),np.array([.1,.8,.1]),.5),5.)
if __name__=="__main__":unittest.main()
