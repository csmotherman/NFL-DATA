import unittest
import numpy as np
import pandas as pd
from half_boundary_research import partition_half,terminal_probs,STATE
class HalfBoundaryTests(unittest.TestCase):
    def test_opening_continuation_terminal_partition(self):
        p=pd.DataFrame({"play_id":[1,2,3,4,5,6],"home_delta":[7,0,3,0,0,0],"away_delta":[0,0,0,0,0,7]})
        s=pd.DataFrame([dict(start_play_id=2,half_clock=1790,start_team="H",sched_home="H",start_field=75,field_bucket="a",lead_bucket="b",start_lead=7,snaps=2,valid_start=True,start_score_reconciled=True,research_eligible=True),
                        dict(start_play_id=4,half_clock=120,start_team="A",sched_home="H",start_field=65,field_bucket="a",lead_bucket="b",start_lead=-10,snaps=3,valid_start=True,start_score_reconciled=True,research_eligible=False)])
        z=partition_half(p,s,"g",1)
        self.assertEqual(z.kind.tolist(),["opening","continuation","terminal"])
        self.assertEqual(z.home_points.tolist(),[7,3,0])
        self.assertEqual(z.away_points.tolist(),[0,0,7])
        self.assertEqual(z.elapsed.tolist(),[10,1670,120])
        self.assertEqual(z.records.sum(),6)
        self.assertEqual(z.points_for.iloc[-1],7)
        self.assertTrue(z.start_state_valid.iloc[-1])
        self.assertFalse(z.source_drive_eligible.iloc[-1])
        self.assertTrue(pd.isna(z.next_field.iloc[-1]))
        no=partition_half(p,s.iloc[:0],"g",1)
        self.assertTrue(no.no_candidate_half.iloc[0])
        self.assertEqual(no.home_points.sum(),10)
    def test_terminal_probability_only_current_state(self):
        tr=pd.DataFrame({"fine_clock":["late"]*100+["early"]*100,"field_bucket":["a"]*200,"lead_bucket":["b"]*200,"terminal":[1.]*80+[0.]*120})
        te=tr.iloc[[0,199]].copy()
        a=terminal_probs(tr,te)
        te["terminal"]=1-te.terminal
        b=terminal_probs(tr,te)
        for k in a:np.testing.assert_allclose(a[k],b[k])
        self.assertGreater(a["clock_context"][0],a["clock_context"][1])
if __name__=="__main__":unittest.main()
