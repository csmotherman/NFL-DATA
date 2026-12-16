import unittest
import pandas as pd
from football_count_semantics import candidates,compare,COLS
class CountSemanticsTests(unittest.TestCase):
    def test_variants_are_distinct(self):
        rows=[]
        for i,(kind,spike,aborted,pa,ra) in enumerate([("pass",0,0,1,0),("qb_spike",1,0,1,0),("run",0,1,0,1),("run",0,0,0,1)]):
            r=dict.fromkeys(COLS,None);r.update(game_id="g",play_id=i,posteam="A",defteam="B",play_type=kind,qb_spike=spike,qb_kneel=0,qb_scramble=0,aborted_play=aborted,pass_attempt=pa,rush_attempt=ra,sack=0,play_deleted=0,penalty=0,lateral_reception=0,lateral_rush=0,passer_player_id="P",rusher_player_id="R",rush=ra);rows.append(r)
        p,t,v=candidates(pd.DataFrame(rows))
        self.assertEqual(t.iloc[0].attempt_all_legal,2)
        self.assertEqual(t.iloc[0].attempt_no_spike,1)
        self.assertEqual(t.iloc[0].carry_no_aborted,1)
        r,d,_=compare(p,t,v,pd.DataFrame({"game_id":["g"],"team":["A"],"attempts":[1],"carries":[1]}))
        self.assertEqual(d.iloc[0].attempt_diff,1)
        self.assertEqual(d.iloc[0].carry_diff,1)
if __name__=="__main__":unittest.main()
