import unittest
import pandas as pd
from fantasy_role_matchups import role_group,pairwise
class RoleTests(unittest.TestCase):
    def test_roles_only_prior_usage(self):
        x=pd.DataFrame({"position":["TE","TE","RB","RB","WR","QB"],"targets_3":[6,4,4,1,8,0],"carries_3":[0,0,16,15,0,5]})
        self.assertEqual(role_group(x).tolist(),["TE_high_target","TE_lower_target","RB_receiving","RB_high_carry","WR_high_target","QB_mobile"])
    def test_close_pair_comparison(self):
        rows=[]
        for name,pa,pb in [("base",10,9),("dvp",8,11),("defense",10,9),("role_interactions",8,11)]:
            for g,t,i,p,y in [("g1","A","a",pa,2),("g2","B","b",pb,12)]:
                rows.append(dict(game_id=g,team=t,player_id=i,week=1,season=2026,position="TE",target="actual",variant=name,pred=p,actual=y))
        out={a["variant"]:a for a in pairwise(pd.DataFrame(rows))}
        self.assertEqual(out["dvp"]["win_rate"],1)
        self.assertEqual(out["dvp"]["delta_points"],10)
        self.assertEqual(out["base"]["win_rate"],0)
if __name__=="__main__":unittest.main()
