import unittest
import numpy as np
from personnel_joint_simulation import transport,scoring,QB,TARGET,RUN
class PersonnelJointTests(unittest.TestCase):
    def test_transport_conserves_and_recovers_new_candidate(self):
        c=np.tile([20,0,10],(64,1));w=np.full(64,1/64)
        q=transport(c,w,np.array([.3,.4,.3]),np.random.default_rng(1))
        np.testing.assert_array_equal(q.sum(axis=1),c.sum(axis=1))
        self.assertGreater(q[:,1].mean(),10)
        np.testing.assert_array_equal(transport(c,w,np.array([2/3,0,1/3]),np.random.default_rng(1)),c)
    def test_scoring_capacity_and_td_reconciliation(self):
        class EmptyExtra:
            def sample(self,*args):return np.zeros(4)
        ids={QB:["q"],TARGET:["w"],RUN:["r"]}
        arr={QB:np.full((64,1),4),TARGET:np.full((64,1),2),RUN:np.full((64,1),3)}
        ex={QB:np.tile([[[2,20]]],(64,1,1)),TARGET:np.tile([[[2,20]]],(64,1,1)),RUN:np.full((64,1,1),10)}
        support,y,short=scoring(ids,ex,arr,"A","B",np.tile([3,1],(64,1)),EmptyExtra(),np.random.default_rng(1))
        np.testing.assert_allclose(y[:,support.index("q")],8.8)
        np.testing.assert_allclose(y[:,support.index("w")],16)
        np.testing.assert_allclose(y[:,support.index("r")],7)
        np.testing.assert_array_equal(short,np.tile([1,0],(64,1)))
if __name__=="__main__":unittest.main()
