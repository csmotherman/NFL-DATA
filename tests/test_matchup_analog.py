import unittest
import numpy as np
import pandas as pd
from matchup_analog_research import distances,estimate,features
class AnalogTests(unittest.TestCase):
    def test_similarity_prefers_matching_style(self):
        h=pd.DataFrame({"a":[0.,1.,8.,9.],"b":[0.,1.,8.,9.],"residual":[3.,3.,-3.,-3.]})
        r=pd.Series({"a":0.,"b":0.})
        d=distances(h,r,["a","b"])
        self.assertLess(d[0],d[-1])
        adj,support=estimate(h,r,np.ones(4),["a","b"])
        self.assertGreater(adj,0.)
        self.assertLess(adj,3.)
        self.assertLessEqual(support,4.)
    def test_missing_and_shrinkage(self):
        h=pd.DataFrame({"a":[0.,1.],"b":[1.,0.],"residual":[4.,5.]})
        r=pd.Series({"a":np.nan,"b":np.nan})
        self.assertEqual(estimate(h,r,np.ones(2),["a","b"]),(0.,0.))
        self.assertEqual(estimate(h,r,np.zeros(2)),(0.,0.))
if __name__=="__main__":unittest.main()
