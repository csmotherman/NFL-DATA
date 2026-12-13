import unittest
import numpy as np
import pandas as pd
from script_player_execution import simulate,actual_matrix,TARGET,RUN,QB,OTHER
class ExecutionTests(unittest.TestCase):
    def test_qb_receiver_reconciliation(self):
        rows=[]
        for i in range(3):
            for role,actor,n in [(QB,"q1",2),(QB,"q2",3),(TARGET,"r1",3),(TARGET,"r2",1),(RUN,"b1",4)]:
                rows.append({"draw":i,"population":role,"actor_id":actor,"opportunities":n})
        class Model:
            def sample(self,team,opp,actor,n,rng,personal):
                return np.tile([1.,10.],(n,1))
        ids,out=simulate(pd.DataFrame(rows),"H","A",{TARGET:Model(),RUN:Model()},np.random.default_rng(42),True)
        np.testing.assert_array_equal(out[QB].sum(axis=1),out[TARGET].sum(axis=1))
        np.testing.assert_array_equal(out[TARGET].sum(axis=1),np.tile([4.,40.],(3,1)))
        np.testing.assert_array_equal(out[RUN][:,0,0],[40,40,40])
        self.assertTrue((out[QB][:,:,0]<=np.array([2,3])).all())
    def test_unknown_actor_is_not_lost(self):
        t=pd.DataFrame({"actor_id":["r1","new"],"qb_id":["q1","newq"],"catch":[1.,1.],"yards":[12.,8.]})
        np.testing.assert_array_equal(actual_matrix(t,t,TARGET,["r1",OTHER]),[[1,12],[1,8]])
        np.testing.assert_array_equal(actual_matrix(t,t,QB,["q1",OTHER]),[[1,12],[1,8]])
    def test_excess_targets_fail(self):
        g=pd.DataFrame({"draw":[0,0,0],"population":[QB,TARGET,RUN],"actor_id":["q","r","b"],"opportunities":[1,2,0]})
        with self.assertRaises(ValueError):simulate(g,"H","A",{},np.random.default_rng(1),True)
if __name__=="__main__":unittest.main()
