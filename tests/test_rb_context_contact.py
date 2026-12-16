import unittest
import pandas as pd
from rb_context_contact import join_ftn,contact_join
class ContactTests(unittest.TestCase):
    def test_ftn_exact_and_duplicate_exclusion(self):
        a=pd.DataFrame({"game_id":["g"]*3,"play_id":[1,2,3],"direction":["left"]*3})
        b=pd.DataFrame({"nflverse_game_id":["g"]*4,"nflverse_play_id":[1,2,2,4],"n_defense_box":[7,8,9,6]})
        x=join_ftn(a,b)
        self.assertEqual(len(x),1)
        self.assertEqual(x.iloc[0].box,7)
    def test_contact_id_and_yard_reconciliation(self):
        p=pd.DataFrame({"pfr_id":["p","q"],"gsis_id":["a","b"]})
        a=pd.DataFrame({"game_id":["g","g"],"team":["LA","LA"],"pfr_player_id":["p","q"],"carries":[10,10],"rushing_yards_before_contact":[20,20],"rushing_yards_after_contact":[30,30],"rushing_broken_tackles":[2,3]})
        b=pd.DataFrame({"game_id":["g","g"],"team":["LA","LA"],"player_id":["a","b"],"season":[2025]*2,"week":[1]*2,"position":["RB"]*2,"carries":[10,10],"rushing_yards":[50,60]})
        x,r=contact_join(a,p,b)
        self.assertEqual(x.player_id.tolist(),["a"])
        self.assertEqual(r["matched_carries"],10.)
        self.assertEqual(r["official_carries"],20.)
if __name__=="__main__":unittest.main()
