import unittest
from types import SimpleNamespace
import numpy as np
import pandas as pd
from matchup_joint_research import Donors,VECTOR,feasible
class MatchupJointTests(unittest.TestCase):
    def test_clock_feasibility(self):
        self.assertEqual(feasible(np.array([False,False,True]),np.array([100,20,80]),30).tolist(),[False,True,True])
    def test_draws_use_joint_donors_and_exact_terminal_clock(self):
        t=pd.DataFrame([dict(start_clock=100,start_field=70,start_lead=0,half=1,start_team="A",opponent_team="B",points_for=7,points_against=0,elapsed=80,terminal=0,next_field=70,same_offense=0,snaps=6),
                        dict(start_clock=20,start_field=70,start_lead=0,half=1,start_team="C",opponent_team="D",points_for=0,points_against=0,elapsed=20,terminal=1,next_field=0,same_offense=0,snaps=1)])
        r=SimpleNamespace(start_clock=10,start_field=70,start_lead=0,half=1,start_team="A",opponent_team="B")
        draws=Donors(t).draw(r,np.random.default_rng(42))
        for d in draws.values():
            self.assertTrue(np.all(d[:,3]==1))
            self.assertTrue(np.all(d[:,2]==10))
            self.assertTrue(np.all(d[:,4]==0))
    def test_terminal_and_continuation_draws_are_valid(self):
        t=pd.DataFrame([dict(start_clock=200,start_field=70,start_lead=0,half=1,start_team="A",opponent_team="B",points_for=7,points_against=0,elapsed=80,terminal=0,next_field=70,same_offense=0,snaps=6),
                        dict(start_clock=100,start_field=70,start_lead=0,half=1,start_team="C",opponent_team="D",points_for=0,points_against=0,elapsed=100,terminal=1,next_field=0,same_offense=0,snaps=1)])
        r=SimpleNamespace(start_clock=100,start_field=70,start_lead=0,half=1,start_team="A",opponent_team="B")
        for d in Donors(t).draw(r,np.random.default_rng(42)).values():
            self.assertTrue(feasible(d[:,3].astype(bool),d[:,2],100).all())
            self.assertTrue(np.all(d[d[:,3]==0,0]==7))
if __name__=="__main__":unittest.main()
