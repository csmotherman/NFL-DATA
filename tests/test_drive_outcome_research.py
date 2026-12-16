import unittest
import numpy as np
import pandas as pd
from drive_outcome_research import fit_probs,OUTCOMES

class DriveOutcomeTests(unittest.TestCase):
    def test_probability_mass_and_unseen_context(self):
        tr=pd.DataFrame({"fixed_drive_result":["Punt","Touchdown","Punt"],"field_bucket":["81-100"]*3,"lead_bucket":["tied_or_leading_7"]*3,"clock_bucket":["901-1800"]*3,"team":["A","A","B"],"opponent_team":["B","B","A"]})
        te=pd.DataFrame({"field_bucket":["81-100","1-20"],"lead_bucket":["tied_or_leading_7","leading_8plus"],"clock_bucket":["901-1800","0-120"],"team":["A","C"],"opponent_team":["B","D"]})
        for variant in ("league","context","context_team_opponent"):
            p=fit_probs(tr,te,variant)
            self.assertEqual(p.shape,(2,len(OUTCOMES)))
            self.assertTrue(np.allclose(p.sum(axis=1),1))
            self.assertTrue((p>0).all())
        np.testing.assert_allclose(fit_probs(tr,te,"league")[1],fit_probs(tr,te,"context_team_opponent")[1])
if __name__=="__main__":unittest.main()
