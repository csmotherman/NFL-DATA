import unittest
import pandas as pd
import numpy as np
from player_execution_research import attach,KEY
class PlayerExecutionTests(unittest.TestCase):
    def test_current_game_outcome_does_not_change_history(self):
        rows=[]
        for week in range(1,4):
            for _ in range(10):
                rows.append(dict(game_id=f"g{week}",season=2025,week=week,gameday=pd.Timestamp("2025-09-01")+pd.Timedelta(days=week*7),team="A",opponent_team="B",actor_id="P",epa=float(week)))
        p=pd.DataFrame(rows)
        a=attach(p,"epa")
        p.loc[p.week.eq(3),"epa"]=1000
        b=attach(p,"epa")
        cols=["team_8","opponent_team_8","actor_id_3","actor_id_8","actor_id_16"]
        np.testing.assert_allclose(a.loc[a.week.eq(3),cols],b.loc[b.week.eq(3),cols])
        self.assertAlmostEqual(a.loc[a.week.eq(3),"actor_id_8"].iloc[0],1.5)
if __name__=="__main__":unittest.main()
