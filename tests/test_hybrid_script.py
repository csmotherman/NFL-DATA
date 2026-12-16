import unittest
import numpy as np
import pandas as pd
from hybrid_script_research import record_path,score_vector,script_metrics
class ScriptTests(unittest.TestCase):
    def test_recorded_half_score_and_opposing_points(self):
        class Fake:
            def draw(self,clock,field,lead,half,off,de,units,rng):
                return np.array([7,2,clock,1,0,0,4]),False
        op=np.array([[0,75,1,3,0],[5,80,0,0,0]],float)
        a,trace=record_path(Fake(),op,"H","A",np.random.default_rng(2))
        np.testing.assert_array_equal(a,[10,2,2,7,4,4,1,1])
        np.testing.assert_array_equal(score_vector(a[None,:]),[[12,9]])
        self.assertEqual(len(trace),2)
    def test_identical_script_zero_loss(self):
        y=np.array([10.,7.,14.,10.,60.,61.,11.,10.])
        a=np.tile(y,(4,1))
        r=script_metrics(a,np.full(4,.25),y)
        self.assertEqual(r["joint_energy"],0.)
        self.assertEqual(r["compound_brier"],0.)
        self.assertEqual(r["half_margin_crps"],0.)
if __name__=="__main__":unittest.main()
