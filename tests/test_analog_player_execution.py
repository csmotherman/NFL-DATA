import unittest
import numpy as np
import pandas as pd
from analog_player_execution import donor_weights,Match
class AnalogExecutionTests(unittest.TestCase):
    def test_weights_prefer_similar_and_keep_support(self):
        h=pd.DataFrame({"a":[0.,1.,8.],"b":[0.,1.,8.]})
        w=donor_weights(h,pd.Series({"a":0.,"b":0.}),["a","b"],np.ones(2))
        self.assertAlmostEqual(w.sum(),1.)
        self.assertGreater(w[0],w[2])
        self.assertTrue((w>=.5/3).all())
        np.testing.assert_allclose(donor_weights(h,pd.Series({"a":np.nan,"b":np.nan}),["a","b"],np.ones(2)),np.full(3,1/3))
    def test_random_stream_and_joint_pairs(self):
        class P:
            league=np.array([[0.,0.],[1.,9.],[1.,23.]])
            off={};de={};players={}
        p=P()
        a=Match(p,"A","B",pd.Series(dtype=float),False)
        b=Match(p,"A","B",pd.Series(dtype=float),True)
        r1=np.random.default_rng(7);r2=np.random.default_rng(7)
        x=a.sample("A","B","unknown",20,r1,True)
        y=b.sample("A","B","unknown",20,r2,True)
        np.testing.assert_array_equal(x,y)
        self.assertEqual(r1.random(),r2.random())
        self.assertTrue((x[x[:,0]==0,1]==0).all())
if __name__=="__main__":unittest.main()
