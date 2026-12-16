import unittest
import numpy as np
import pandas as pd
from joint_ppr_audit import weighted_components,score_paths,cohort,fit_calibration
class JointPPRTests(unittest.TestCase):
    def test_scoring_and_draw_alignment(self):
        ex=[];td=[];f=[]
        for i in range(64):
            for pid,metric,value in [("wr","receptions",5),("wr","receiving_yards",60),("qb","target_passing_yards",60),("rb","rushing_yards",40)]:
                ex.append(dict(game_id="g",team="A",actor_id=pid,draw=i,metric=metric,value=value))
            for pid,role,value in [("wr","receptions",1),("qb","target_completions",1),("rb","designed_rushes",0)]:
                td.append(dict(game_id="g",team="A",actor_id=pid,draw=i,role=role,touchdowns=value))
            f.append(dict(game_id="g",draw=i,variant="context_units",weight=1/64))
        _,m=score_paths(weighted_components(pd.DataFrame(ex),pd.DataFrame(td)),pd.DataFrame(f))
        p=m.set_index("actor_id").sim
        self.assertAlmostEqual(p["wr"],17.)
        self.assertAlmostEqual(p["qb"],6.4)
        self.assertAlmostEqual(p["rb"],4.)
        ex[0]["value"]=np.nan
        with self.assertRaises(ValueError):weighted_components(pd.DataFrame(ex),pd.DataFrame(td))
    def test_calibration_prior_year_only(self):
        x=pd.DataFrame({"position":["RB"]*61,"season":[2025]*60+[2026],"covered":[True]*61,"sim":np.arange(61,dtype=float),"direct":np.arange(61,dtype=float),"actual":np.r_[np.arange(60,dtype=float),1e9]})
        a=fit_calibration(x)
        x.loc[60,"actual"]=-1e9
        b=fit_calibration(x)
        self.assertAlmostEqual(a.loc[60,"blend"],b.loc[60,"blend"])
        self.assertTrue(pd.isna(a.loc[0,"blend"]))
if __name__=="__main__":unittest.main()
