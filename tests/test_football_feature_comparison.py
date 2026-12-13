import unittest
import pandas as pd
from football_feature_comparison import groups,build_game_table
class ComparisonTests(unittest.TestCase):
    def test_family_separation(self):
        c=["home_off_epa_per_play__all","home_off_epa_per_play__red_zone","away_def_dropback_epa__blitz","home_opp_def_snaps_8","home_actual_clock","home_score"]
        g=groups(c)
        self.assertEqual(g["basic"],[c[0]])
        self.assertEqual(g["situational"],[c[1]])
        self.assertEqual(g["tactical"],[c[2]])
        self.assertEqual(g["pace"],[c[3]])
    def test_one_row_per_game(self):
        off=pd.DataFrame({"game_id":["g","g"],"team":["A","B"],"off_epa_per_play__all":[.1,.2]})
        de=pd.DataFrame({"game_id":["g","g"],"team":["A","B"],"def_epa_per_play__all":[.3,.4]})
        ctx=pd.DataFrame({"game_id":["g","g"],"team":["A","B"],"regulation_snaps":[50,60],"scrimmage_drives":[10,11],"actual_clock":[30,31],"actual_neutral_clock":[29,30],"actual_dropback_rate":[.5,.6]})
        s=pd.DataFrame({"game_id":["g"],"season":[2025],"week":[1],"home_team":["A"],"away_team":["B"],"home_score":[20],"away_score":[10],"spread_line":[3],"total_line":[40]})
        g=build_game_table(off,de,ctx,s)
        self.assertEqual(len(g),1)
        self.assertEqual(g.iloc[0].total_snaps,110)
        self.assertEqual(g.iloc[0].home_def_epa_per_play__all,.3)
        self.assertEqual(g.iloc[0].margin,10)
if __name__=="__main__":unittest.main()
