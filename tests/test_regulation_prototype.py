import unittest
import numpy as np
import pandas as pd
from regulation_prototype import Pool,Sampler,simulate,opening_pairs,crps,prior
class RegulationTests(unittest.TestCase):
    def test_pool_exact_clock(self):
        v=np.array([[7,0,200,0,70,0,5],[0,0,60,1,0,0,2],[3,0,20,0,75,0,4]],float)
        p=Pool(v,[0,1,2])
        self.assertEqual(p.count(30),2)
        self.assertEqual(p.count(0),1)
        self.assertEqual(p.pick(0,np.random.default_rng(2)),1)
    def test_complete_two_halves_and_orientation(self):
        class Fake:
            def draw(self,clock,field,lead,half,off,de,units,rng):
                return np.array([7,0,clock,1,0,0,4]),False
        op=np.array([[0,75,1,0,0],[5,80,0,0,0]],float)
        d=simulate(Fake(),op,"H","A",False,np.random.default_rng(2))
        np.testing.assert_array_equal(d,[7,7,4,4,1,1,0,0])
    def test_continuation_and_same_side(self):
        class Fake:
            def draw(self,clock,field,lead,half,off,de,units,rng):
                if clock>1700:return np.array([3,0,100,0,75,1,4]),False
                return np.array([7,0,clock,1,0,0,3]),False
        d=simulate(Fake(),np.array([[0,75,1,0,0],[0,75,0,0,0]]),"H","A",False,np.random.default_rng(2))
        np.testing.assert_array_equal(d,[10,10,7,7,2,2,0,0])
    def test_crps_constant(self):
        self.assertEqual(crps([10,10,10],14),4.)
    def test_prior_cutoff(self):
        x=pd.DataFrame({"season":[2024,2025,2025,2025],"week":[10,1,2,3],"gameday":pd.to_datetime(["2024-11-01","2025-09-01","2025-09-08","2025-09-15"])})
        self.assertEqual(len(prior(x,2025,2,pd.Timestamp("2025-09-08"))),2)
    def test_paired_opening(self):
        z=pd.DataFrame({"game_id":["g","g"],"season":[2025,2025],"week":[1,1],"half":[1,2],"kind":["opening"]*2,"clock_order_valid":[True]*2,"no_candidate_half":[False]*2,"next_field":[70,80],"elapsed":[5,0],"next_team":["H","A"],"home_points":[0,0],"away_points":[0,0]})
        s=pd.DataFrame({"game_id":["g"],"home_team":["H"],"away_team":["A"],"gameday":["2025-09-01"]})
        a=opening_pairs(z,s)
        self.assertEqual(a.next_home_1.iloc[0],1)
        self.assertEqual(a.next_home_2.iloc[0],0)
if __name__=="__main__":unittest.main()
