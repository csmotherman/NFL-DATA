import unittest
import numpy as np
import pandas as pd
from tactical_matchup_research import attach_history,profiles,fit_exposure,STATE
class TacticalTests(unittest.TestCase):
    def test_history_does_not_use_current_game(self):
        rows=[]
        for w in (1,2,3):
            for i in range(40):
                rows.append(dict(game_id=f"g{w}",team="A",opponent_team="B",season=2025,week=w,gameday=pd.Timestamp("2025-09-01")+pd.Timedelta(days=7*w),exposure=float(i%2),epa=float(w)))
        p=pd.DataFrame(rows)
        a=attach_history(p)
        b=p.copy();b.loc[b.week.eq(3),"epa"]=999
        b=attach_history(b)
        np.testing.assert_allclose(a.loc[a.week.eq(3),"off_unit_epa"],b.loc[b.week.eq(3),"off_unit_epa"])
        self.assertAlmostEqual(a.loc[a.week.eq(3),"off_unit_epa"].iloc[0],1.5)
    def test_exposure_prediction_ignores_actual_test_exposure(self):
        tr=pd.DataFrame({k:["a"]*60 for k in STATE});tr["exposure"]=[0.,1.]*30
        te=tr.iloc[:2].copy()
        a=fit_exposure(tr,te,[])
        te["exposure"]=1-te.exposure
        np.testing.assert_allclose(a,fit_exposure(tr,te,[]))
if __name__=="__main__":unittest.main()
