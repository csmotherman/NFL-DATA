import unittest
import numpy as np
import pandas as pd
from directional_matchup_research import aggregate,unit_profiles,attach,aligned_probs,CATEGORIES
class DirectionTests(unittest.TestCase):
    def test_unknown_is_preserved_and_future_labels_excluded(self):
        cats=CATEGORIES["designed_run"]
        rows=[]
        for w in (1,2,3):
            for i,c in enumerate(cats):
                rows.append(dict(game_id=f"g{w}",team="A",opponent_team="B",season=2025,week=w,gameday=pd.Timestamp("2025-09-01")+pd.Timedelta(days=w*7),subtype=c,epa=float(i)))
        p=pd.DataFrame(rows)
        g=aggregate(p,cats)
        self.assertTrue(g.n3.eq(1).all())
        a=attach(p,cats)
        b=p.copy();b.loc[b.week.eq(3),"subtype"]="run_left";b.loc[b.week.eq(3),"epa"]=100
        b=attach(b,cats)
        cols=[f"off_share{i}" for i in range(len(cats))]
        np.testing.assert_allclose(a.loc[a.week.eq(3),cols],b.loc[b.week.eq(3),cols])
        self.assertTrue(np.allclose(a[cols].sum(axis=1),1))
    def test_probability_alignment(self):
        class Model:
            classes_=["run_middle","run_left"]
            def predict_proba(self,x):return np.tile([.7,.3],(len(x),1))
        p=aligned_probs(Model(),pd.DataFrame({"a":[1,2]}),CATEGORIES["designed_run"])
        self.assertTrue(np.allclose(p.sum(axis=1),1))
        self.assertGreater(p[0,1],p[0,0])
        self.assertTrue((p>0).all())
if __name__=="__main__":unittest.main()
