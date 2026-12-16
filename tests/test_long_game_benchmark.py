import unittest
import numpy as np
import pandas as pd
from long_game_benchmark import crps,scores,residual_paths,frozen_selector
class LongGameTests(unittest.TestCase):
    def test_crps_exact(self):
        x=np.array([0.,3.,7.]);w=np.array([.2,.3,.5])
        self.assertAlmostEqual(crps(x,w,4.),w@abs(x-4)-.5*w@abs(x[:,None]-x[None,:])@w)
    def test_regulation_tie_label(self):
        a=np.array([[7.,7.],[14.,7.],[0.,3.]])
        q=scores(a,np.array([.5,.25,.25]),7,7)
        self.assertEqual(q["tie_actual"],1);self.assertEqual(q["winner_correct"],1)
    def test_paired_residual(self):
        h=pd.DataFrame(dict(home_points=[21,17],away_points=[14,24],ph=[20,20],pa=[20,20]))
        np.testing.assert_equal(residual_paths(np.array([20,20]),h),[[21,14],[17,24]])
    def test_selector_never_uses_current_year_results(self):
        a=pd.DataFrame(dict(season=[2024,2024,2025,2025],game_id=["g","g","h","h"],model=["A","B","A","B"],margin_crps=[1.,2.,100.,0.],total_crps=[1.,2.,100.,0.]))
        z=frozen_selector(a);self.assertEqual(z.selected_model.tolist(),["A"])
if __name__=="__main__":unittest.main()
