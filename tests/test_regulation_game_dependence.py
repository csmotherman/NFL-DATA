import unittest
import numpy as np
import pandas as pd
from regulation_game_dependence import weights,half_residuals,score_features
class DependenceTests(unittest.TestCase):
    def test_reweighting_preserves_support(self):
        a=np.array([[7.,0.],[14.,10.],[28.,14.],[35.,28.]])
        w=weights(a,[0.,.5,0.,0.])
        self.assertAlmostEqual(w.sum(),1.)
        self.assertTrue(np.all(w>0))
        self.assertGreater(w[-1],w[0])
        np.testing.assert_allclose(weights(a,np.zeros(4)),np.full(4,.25))
    def test_orientation(self):
        x=pd.DataFrame({"game_id":["g"]*4,"half":[1,1,2,2],"start_play_id":[1,2,3,4],"season":[2025]*4,"variant":["context_units"]*4,"actual_off_points":[7,0,3,0],"pred_off_points":[2,2,2,2],"actual_points":[7,0,3,0],"pred_points":[2,2,2,2]})
        s=x[["game_id","half","start_play_id"]].copy()
        s["start_team"]=["A","B","A","B"]
        r=half_residuals(x,s).iloc[0]
        self.assertEqual(r.total_resid_1,3)
        self.assertEqual(r.contrast_resid_1,7)
        self.assertEqual(r.total_resid_2,-1)
        self.assertEqual(r.contrast_resid_2,3)
if __name__=="__main__":unittest.main()
