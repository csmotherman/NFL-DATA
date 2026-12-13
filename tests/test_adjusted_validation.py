import unittest
import pandas as pd
from adjusted_validation import raw_profile
class RawTests(unittest.TestCase):
    def test_recency_and_shrinkage(self):
        f=pd.DataFrame({"team":["A","A","B"],"numerator":[20.,100.,30.],"denominator":[10.,100.,30.],"recency":[1.,.2,1.]})
        r=raw_profile(f,"team",1.)
        self.assertAlmostEqual(r.loc["A","raw"],40/30)
        self.assertAlmostEqual(r.loc["A","shrunk"],140/130)
        self.assertEqual(r.loc["A","denominator"],110)
if __name__=="__main__":unittest.main()
