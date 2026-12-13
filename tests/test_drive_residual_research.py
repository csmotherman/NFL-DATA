import unittest
import numpy as np
import pandas as pd
from drive_residual_research import residual_probabilities,prior_history
from drive_outcome_research import fit_probs
class ResidualTests(unittest.TestCase):
    def test_unknown_team_retains_context(self):
        tr=pd.DataFrame({"game_id":["g1","g1","g2"],"gameday":pd.to_datetime(["2025-09-01","2025-09-01","2025-09-08"]),"fixed_drive_result":["Punt","Touchdown","Punt"],"field_bucket":["81-100"]*3,"lead_bucket":["tied_or_leading_7"]*3,"clock_bucket":["901-1800"]*3,"team":["A","A","B"],"opponent_team":["B","B","A"]})
        te=pd.DataFrame({"field_bucket":["1-20"],"lead_bucket":["leading_8plus"],"clock_bucket":["0-120"],"team":["C"],"opponent_team":["D"]})
        np.testing.assert_allclose(residual_probabilities(tr,te),fit_probs(tr,te,"context"))
    def test_cutoff_excludes_same_week_and_late_games(self):
        x=pd.DataFrame({"season":[2024,2025,2025,2025],"week":[18,1,2,3],"gameday":pd.to_datetime(["2025-01-05","2025-09-01","2025-09-20","2025-09-15"])})
        v=prior_history(x,2025,3,pd.Timestamp("2025-09-15"))
        self.assertEqual(v.index.tolist(),[0,1])
if __name__=="__main__":unittest.main()
