import unittest
import numpy as np
from regulation_diagnostics import crps_parts,mix_crps,fit_weight,metrics
class DiagnosticsTests(unittest.TestCase):
    def test_constant_forecasts(self):
        p=crps_parts([0,0],[10,10],10)
        self.assertAlmostEqual(mix_crps(p,0),10)
        self.assertAlmostEqual(mix_crps(p,1),0)
        self.assertAlmostEqual(fit_weight([p]),1)
    def test_equal_models(self):
        p=crps_parts([1,2],[1,2],3)
        self.assertAlmostEqual(mix_crps(p,.3),mix_crps(p,.9))
    def test_paired_distribution(self):
        a=np.array([[10.,10.],[20.,0.]])
        m=metrics(a,np.array([.5,.5]),0,20)
        self.assertAlmostEqual(m["tie_prob"],.5)
        self.assertAlmostEqual(m["total_sd"],0)
        self.assertAlmostEqual(m["margin_sd"],10)
        self.assertAlmostEqual(m["margin_bias"],10)
if __name__=="__main__":unittest.main()
