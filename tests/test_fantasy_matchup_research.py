import unittest
import pandas as pd
from fantasy_matchup_research import earlier,position_panel,POS,STATS
class FantasyMatchupTests(unittest.TestCase):
    def test_future_and_same_week_excluded(self):
        x=pd.DataFrame({"season":[2025,2025,2025,2025],"week":[1,2,3,4],"gameday":pd.to_datetime(["2025-09-07","2025-09-14","2025-09-13","2025-09-28"])})
        self.assertEqual(earlier(x,2025,3,pd.Timestamp("2025-09-20")).week.tolist(),[1,2])
    def test_group_residual_uses_earlier_only(self):
        g=pd.DataFrame({"game_id":["g1","g2","g3","g4"],"team":["A"]*4,"opponent_team":["B"]*4,"season":[2025]*4,"week":[1,2,3,4],"gameday":pd.date_range("2025-09-07",periods=4,freq="7D")})
        p=g[["game_id","team"]].copy();p["position"]="TE";p["fantasy_points_ppr"]=[5.,10.,15.,100.]
        r=position_panel(p,g)
        z=r.loc[r.game_id.eq("g4")&r.position.eq("TE")].iloc[0]
        self.assertAlmostEqual(z.expected_group,10.)
        self.assertAlmostEqual(z.group_residual,90.)
        self.assertEqual(len(r),4*len(POS))
if __name__=="__main__":unittest.main()
