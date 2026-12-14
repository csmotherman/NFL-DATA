import unittest
import numpy as np
import pandas as pd
from rb_talent_research import fit_effects,ratings,ngs_audit,CONTEXT
class TalentTests(unittest.TestCase):
    def test_teammate_adjustment(self):
        rows=[]
        # Team B environment raises both runners by two yards. Each team
        # has a stronger and weaker runner under the same circumstances.
        for team,offset in [("A",0),("B",2)]:
            for player,skill in [("good",1),("bad",-1)]:
                for i in range(200):
                    rows.append(dict(player_id=team+player,offense="2025_"+team,defense="2025_C",game_id=str(i//20),yards=4+offset+skill,**{k:"same" for k in CONTEXT}))
        r=ratings(pd.DataFrame(rows),"yards",100.)
        self.assertGreater(r.loc["Agood","adjusted"],r.loc["Abad","adjusted"])
        self.assertGreater(r.loc["Bgood","adjusted"],r.loc["Bbad","adjusted"])
        self.assertLess(abs(r.loc["Agood","adjusted"]-r.loc["Bgood","adjusted"]),2.)
    def test_ngs_exact_matching(self):
        a=pd.DataFrame(dict(season=[2025,2025],week=[1,2],season_type=["REG","REG"],player_position=["RB","RB"],team_abbr=["LAR","LAR"],player_gsis_id=["a","a"],rush_attempts=[10,11],rush_yards=[50,60],expected_rush_yards=[40,50],rush_yards_over_expected=[10,10]))
        b=pd.DataFrame(dict(season=[2025,2025],week=[1,2],team=["LA","LA"],player_id=["a","a"],position=["RB","RB"],carries=[10,12],rushing_yards=[50,60]))
        v,r=ngs_audit(a,b,2025)
        self.assertEqual(len(v),1)
        self.assertEqual(r["matched_attempts"],10)
        self.assertEqual(r["official_rb_attempts"],22)
if __name__=="__main__":unittest.main()
