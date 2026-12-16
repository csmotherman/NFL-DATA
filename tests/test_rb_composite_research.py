import unittest
import numpy as np
import pandas as pd
from rb_composite_research import fit_model,cohort,FULL,make_pairs
class CompositeTests(unittest.TestCase):
    def test_training_cutoff(self):
        x=pd.DataFrame({"target_year":[2024]*60,"ypc_old":np.linspace(3,6,60),"ryoe_new":np.linspace(-1,1,60)})
        model=fit_model(x,["ypc"],"ryoe_new",2024)
        self.assertLess(model.predict([[3.]])[0],model.predict([[6.]])[0])
        x.loc[0,"target_year"]=2025
        with self.assertRaises(ValueError):fit_model(x,["ypc"],"ryoe_new",2024)
    def test_complete_case_matching(self):
        x=pd.DataFrame({k+"_old":[1.,1.,1.] for k in FULL})
        x["ngs_n_old"]=[80,30,80];x["contact_n_old"]=[80,80,80];x["ngs_n_new"]=[80,80,30];x["ryoe_new"]=[1.,2.,3.]
        self.assertEqual(cohort(x,"ryoe_new").index.tolist(),[0])
    def test_mover_qualification(self):
        a=pd.DataFrame({"player_id":["p","q"],"team":["A","A"],"team_n":[1,2],"n":[100,100]})
        b=pd.DataFrame({"player_id":["p","q"],"team":["B","B"],"team_n":[1,1],"n":[100,100]})
        z=make_pairs({2023:a,2024:b})
        self.assertEqual(z.mover.tolist(),[True,False])
if __name__=="__main__":unittest.main()
