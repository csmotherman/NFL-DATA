import unittest
import numpy as np
from regulation_prototype import Pool
from regulation_scoring_bias import Means
from types import SimpleNamespace
class ScoringBiasTests(unittest.TestCase):
    def test_exact_mean_with_clock_limit(self):
        v=np.array([[7,0,200,0,70,0,5],[0,0,60,1,0,0,2],[3,0,20,0,75,0,4]],float)
        p=Pool(v,[0,1,2]);m=Means(SimpleNamespace(v=v))
        a,n=m.pool_mean(p,30)
        self.assertEqual(n,2)
        np.testing.assert_allclose(a,[1.5,0,25,.5,37.5,0,3])
        a,n=m.pool_mean(p,0)
        self.assertEqual(n,1)
        np.testing.assert_allclose(a,[0,0,0,1,0,0,2])
if __name__=="__main__":unittest.main()
