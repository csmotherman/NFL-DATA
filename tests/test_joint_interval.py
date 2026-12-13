import unittest
import numpy as np
import pandas as pd
from joint_interval_research import samples,independent,scores,VECTOR,STATE
class JointIntervalTests(unittest.TestCase):
    def test_identical_marginals(self):
        rng=np.random.default_rng(42)
        d=rng.normal(size=(3,64,len(VECTOR)))
        q=independent(d,rng)
        np.testing.assert_allclose(np.sort(d,axis=1),np.sort(q,axis=1))
    def test_draws_are_observed_joint_vectors_and_ignore_test_labels(self):
        tr=pd.DataFrame([{**dict(zip(STATE,["a","b","c"])),**dict(zip(VECTOR,[i,0,60+i,80,0,3]))} for i in range(20)])
        te=tr.iloc[:2].copy()
        a=samples(tr,te,np.random.default_rng(5))
        te[VECTOR]=999
        b=samples(tr,te,np.random.default_rng(5))
        np.testing.assert_equal(a,b)
        self.assertTrue(np.all(a[:,:,2]==60+a[:,:,0]))
    def test_perfect_constant_outcome(self):
        a=np.array([[7.,0,180,80,0,6]])
        d=np.repeat(a[:,None,:],64,axis=1)
        e,b,_,_=scores(d,a,np.random.default_rng(42))
        np.testing.assert_allclose(e,0)
        np.testing.assert_allclose(b,0)
if __name__=="__main__":unittest.main()
