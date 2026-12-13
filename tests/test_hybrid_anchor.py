import unittest
import numpy as np
import pandas as pd
from hybrid_anchor_research import anchor_weights,score_history,residual_distribution
class AnchorTests(unittest.TestCase):
    def test_weights_move_toward_anchor(self):
        a=np.array([[7.,7.],[14.,14.],[28.,21.],[35.,28.]])
        target=np.array([30.,25.])
        w=anchor_weights(a,target)
        self.assertAlmostEqual(w.sum(),1)
        self.assertTrue(np.all(w>0))
        self.assertLess(np.linalg.norm(w@a-target),np.linalg.norm(a.mean(axis=0)-target))
        np.testing.assert_allclose(anchor_weights(a,a.mean(axis=0)),np.full(4,.25))
    def test_no_same_week_or_future_score(self):
        g=pd.DataFrame({"game_id":["g1","g2","g3"],"season":[2025]*3,"week":[1,2,2],"gameday":pd.to_datetime(["2025-09-01","2025-09-08","2025-09-09"]),"home_team":["H"]*3,"away_team":["A"]*3,"home_points":[10,20,30],"away_points":[7,14,21]})
        z=score_history(g).set_index("game_id")
        self.assertEqual(z.loc["g2","home_pf_3"],10)
        self.assertEqual(z.loc["g3","home_pf_3"],10)
        self.assertEqual(z.loc["g3","away_pa_8"],10)
    def test_residual_pairs_unchanged_when_no_clipping(self):
        h=pd.DataFrame({"home_points":[11,9],"away_points":[15,5],"pred_home":[10,10],"pred_away":[10,10]})
        a=residual_distribution(np.array([20.,20.]),h,np.random.default_rng(42),20)
        self.assertTrue(np.all((a[:,0]-20)*5==a[:,1]-20))
if __name__=="__main__":unittest.main()
