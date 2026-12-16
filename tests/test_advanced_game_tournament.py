import unittest
import numpy as np
import pandas as pd
from advanced_game_tournament import kalman_features,learn_weights,cdf_pair,observation_cdf,distribution
from long_game_benchmark import crps
class AdvancedTests(unittest.TestCase):
    def test_no_same_week_leakage(self):
        x=pd.DataFrame(dict(game_id=["a","b","c"],season=[2024]*3,week=[1,1,2],gameday=pd.to_datetime(["2024-09-05","2024-09-08","2024-09-12"]),home_team=["A","C","A"],away_team=["B","D","C"],neutral=[0,0,0],home_points=[20,27,14],away_points=[17,14,28]))
        a=kalman_features(x)
        x.loc[0,"home_points"]=70
        b=kalman_features(x)
        np.testing.assert_allclose(a.iloc[:2,1:].to_numpy(float),b.iloc[:2,1:].to_numpy(float))
        self.assertNotAlmostEqual(a.loc[2,"kal_home"],b.loc[2,"kal_home"])
    def test_cdf_objective_equals_exact_crps(self):
        a=np.array([[7,7],[14,10],[21,13]],float);w=np.array([.2,.3,.5]);h,away=17,14
        loss=np.square(cdf_pair(a,w)-observation_cdf(h,away)).sum()
        self.assertAlmostEqual(loss,crps(a[:,0]-a[:,1],w,h-away)+crps(a.sum(axis=1),w,h+away))
    def test_simplex_stacking(self):
        f=np.array([[0.,0.,1.],[0.,1.,1.]])
        y=f[0];w=learn_weights(f@f.T,f@y,0.)
        self.assertAlmostEqual(w.sum(),1.)
        self.assertGreater(w[0],.999)
    def test_local_error_weights_are_valid(self):
        h=pd.DataFrame(dict(ph=[21.,25.],pa=[14.,25.],home_points=[28.,27.],away_points=[14.,24.]))
        r=type("Row",(),dict(ph=22.,pa=14.))()
        a,w=distribution(r,h,True)
        self.assertEqual(a.shape,(2,2));self.assertAlmostEqual(w.sum(),1.);self.assertGreater(w[0],w[1])
if __name__=="__main__":unittest.main()
