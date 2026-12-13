import unittest
import pandas as pd
from consolidated_validation import fit_weight,pivot_checked
class ConsolidatedTests(unittest.TestCase):
    def test_convex_weight(self):
        h=pd.DataFrame({"pred__adjusted_additive":[2.,4.],"pred__raw_shrunk_additive":[0.,0.],"actual":[1.,2.],"denominator":[1.,2.]})
        self.assertAlmostEqual(fit_weight(h),.5)
        h["actual"]=10
        self.assertEqual(fit_weight(h),1.)
        h["actual"]=-10
        self.assertEqual(fit_weight(h),0.)
    def test_mismatch_rejected(self):
        x=pd.DataFrame({"game_id":["g","g"],"variant":["a","b"],"actual":[1,2],"pred":[1.,2.]})
        with self.assertRaises(ValueError):pivot_checked(x,["game_id"],["actual"],["pred"])
    def test_matched_pivot(self):
        x=pd.DataFrame({"game_id":["g","g"],"variant":["a","b"],"actual":[1,1],"pred":[1.,2.]})
        p=pivot_checked(x,["game_id"],["actual"],["pred"])
        self.assertEqual(p["pred__a"].iloc[0],1.)
        self.assertEqual(p["pred__b"].iloc[0],2.)
if __name__=="__main__":unittest.main()
