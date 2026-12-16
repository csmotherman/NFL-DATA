import unittest
import numpy as np
import pandas as pd
from matchup_needle_research import fit_predict,selected
class NeedleTests(unittest.TestCase):
    def test_interaction_adds_predictive_signal(self):
        rng=np.random.default_rng(3)
        def data(n):
            a,b=rng.choice([-1.,1.],size=(2,n))
            return pd.DataFrame({"a":a,"b":b,"y":2*a+3*b+8*a*b})
        tr,te=data(3000),data(500)
        p,_,k=fit_predict(tr,te,"y",["a","b"],[("a","b")])
        base,_,_=fit_predict(tr,te,"y",["a","b"])
        self.assertEqual(k,1)
        self.assertLess(np.abs(p-te.y).mean(),np.abs(base-te.y).mean())
        self.assertTrue(np.isfinite(p).all())
    def test_selection_never_reads_2026_error(self):
        rows=[]
        for year in (2024,2025,2026):
            for name,e in (("additive_full",2),("interaction_family",1 if year<2026 else 100),("interaction_depth",3 if year<2026 else 0)):
                rows.append({"season":year,"target":"points","variant":name,"pred":e,"actual":0})
        self.assertEqual(selected(pd.DataFrame(rows))[0]["selected"],"interaction_family")
if __name__=="__main__":unittest.main()
