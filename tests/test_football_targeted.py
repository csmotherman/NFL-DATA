import unittest
import numpy as np
import pandas as pd
from football_targeted_research import shrink_contrast
class TargetedResearchTests(unittest.TestCase):
    def test_sparse_contrast_is_shrunk_or_unknown(self):
        a=pd.Series([.4,.4,.4]);b=pd.Series([.1,.1,.1]);na=pd.Series([10,100,2]);nb=pd.Series([10,100,100])
        v=shrink_contrast(a,b,na,nb)
        self.assertAlmostEqual(v.iloc[0],.3*5/45)
        self.assertGreater(v.iloc[1],v.iloc[0])
        self.assertTrue(np.isnan(v.iloc[2]))
if __name__=="__main__":unittest.main()
