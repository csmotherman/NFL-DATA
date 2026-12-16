import unittest
import numpy as np
import pandas as pd
from rb_history_research import blend,model_fit
class HistoryTests(unittest.TestCase):
    def test_carry_weighted_history(self):
        np.testing.assert_allclose(blend([1.,2.],[3.,np.nan],[100.,100.],[200.,np.nan],.5),[2.,2.])
        np.testing.assert_allclose(blend([1.],[3.],[100.],[200.],0.),[1.])
    def test_future_label_guard(self):
        x=pd.DataFrame({"target_year":[2024]*60,"ryoe":np.linspace(0,1,60),"ryoe_next":np.linspace(0,2,60)})
        model_fit(x,["ryoe"],"ryoe_next",2024)
        x.loc[0,"target_year"]=2025
        with self.assertRaises(ValueError):model_fit(x,["ryoe"],"ryoe_next",2024)
if __name__=="__main__":unittest.main()
