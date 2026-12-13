import unittest
import numpy as np
import pandas as pd
from qb_passing_execution import PassingPools,simulate,QB,TARGET
class PassingTests(unittest.TestCase):
    def test_same_receiver_outcomes_under_workload_only_change(self):
        h=pd.DataFrame({"catch":[0.,1.,1.,1.],"yards":[0.,10.,20.,30.],"team":["A"]*4,"opponent_team":["B"]*4,"actor_id":["r"]*4,"qb_id":["q1","q1","q2","q2"],"game_id":["g1"]*4,"gameday":pd.to_datetime(["2025-01-01"]*4)})
        pool=PassingPools(h)
        old=np.array([[8,0],[2,6],[0,0]])
        new=np.array([[0,8],[7,1],[0,0]])
        t=np.array([[5,1],[3,4],[0,0]])
        ids=["q1","q2"];receivers=["r","other"]
        a=simulate(old,t,ids,receivers,pool,"A","B",42,False)
        b=simulate(new,t,ids,receivers,pool,"A","B",42,False)
        np.testing.assert_array_equal(a[TARGET],b[TARGET])
        for d in (a,b,simulate(new,t,ids,receivers,pool,"A","B",42,True)):
            np.testing.assert_allclose(d[QB].sum(axis=1),d[TARGET].sum(axis=1))
            self.assertTrue((d[TARGET][:,:,0]<=t).all())
        self.assertTrue((a[QB][:,:,0]<=old).all())
        self.assertTrue((b[QB][:,:,0]<=new).all())
    def test_reject_excess_targets(self):
        with self.assertRaises(ValueError):simulate(np.array([[1]]),np.array([[2]]),["q"],["r"],None,"A","B",42,False)
if __name__=="__main__":unittest.main()
