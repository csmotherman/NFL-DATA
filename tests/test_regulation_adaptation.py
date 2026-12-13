import unittest
import numpy as np
import pandas as pd
from regulation_adaptation import AdaptedSampler,scoring_profiles,matchup_theta
class AdaptationTests(unittest.TestCase):
    def test_scoring_tilt_changes_probability_not_tuple(self):
        class Fake:
            v=np.array([[0,0,40,0,75,0,2],[7,0,200,0,70,0,6]],float)
            def draw(self,*args):
                return self.v[args[-1].integers(2)].copy(),False
        f=Fake();sampler=AdaptedSampler(f,f,{"H":.5})
        rng=np.random.default_rng(42)
        d=np.stack([sampler.draw(300,75,0,1,"H","A",False,rng)[0] for _ in range(4000)])
        self.assertGreater((d[:,0]==7).mean(),.58)
        self.assertTrue(np.all((d[:,0]==7)==(d[:,2]==200)))
        self.assertLessEqual(sampler.accepted,sampler.attempts)
    def test_matchup_theta_bounds(self):
        p=(2.,{"H":20.,"A":.01},{"H":.01,"A":20.},1.,1.)
        self.assertEqual(matchup_theta(p,"H","A"),{"H":.5,"A":-.5})
if __name__=="__main__":unittest.main()
