import unittest
import pandas as pd
from football_boxscore_audit import extract,compare,COLS
class BoxscoreTests(unittest.TestCase):
    def test_scramble_kneel_spike_distinctions(self):
        rows=[]
        for i,(kind,kneel,spike,scramble,attempt,rush,sack) in enumerate([("pass",0,0,0,1,0,0),("pass",0,0,0,0,0,1),("run",0,0,1,0,1,0),("qb_kneel",1,0,0,0,1,0),("qb_spike",0,1,0,1,0,0)]):
            r=dict.fromkeys(COLS,None)
            r.update(game_id="g",play_id=i,season=2025,week=1,season_type="REG",posteam="A",defteam="B",play_type=kind,qb_kneel=kneel,qb_spike=spike,qb_scramble=scramble,qb_dropback=int(kind=="pass" or scramble),pass_attempt=attempt,rush_attempt=rush,sack=sack,complete_pass=int(i==0),interception=0,passer_player_id="Q",rusher_player_id="Q" if rush else None,receiver_player_id="W" if i==0 else None,passing_yards=10 if i==0 else None,receiving_yards=10 if i==0 else None,rushing_yards=5 if scramble else -1 if kneel else None,field_goal_attempt=0,down=1)
            rows.append(r)
        team,players,_=extract(pd.DataFrame(rows));x=team.iloc[0]
        self.assertEqual(x.attempts,2);self.assertEqual(x.carries,2);self.assertEqual(x.sacks_suffered,1)
        self.assertEqual(x.analytic_snaps,3);self.assertEqual(x.analytic_dropbacks,3)
        self.assertEqual(x.analytic_designed_runs,0)
        self.assertEqual(x.rushing_yards,4)
    def test_lateral_yardage_credit_without_second_reception(self):
        r=dict.fromkeys(COLS,None)
        r.update(game_id="g",play_id=1,season=2025,week=1,season_type="REG",posteam="A",defteam="B",play_type="pass",qb_kneel=0,qb_spike=0,qb_scramble=0,qb_dropback=1,pass_attempt=1,rush_attempt=0,sack=0,complete_pass=1,interception=0,passer_player_id="Q",receiver_player_id="W",passing_yards=30,receiving_yards=10,lateral_reception=1,lateral_receiver_player_id="X",lateral_receiving_yards=20,field_goal_attempt=0,down=1)
        _,players,_=extract(pd.DataFrame([r]));p=players.set_index("player_id")
        self.assertEqual(p.loc["W","receiving_yards_with_laterals"],10)
        self.assertEqual(p.loc["X","receiving_yards_with_laterals"],20)
        self.assertEqual(p.receptions.sum(),1)
    def test_mismatch_not_silently_repaired(self):
        a=pd.DataFrame({"game_id":["g"],"team":["A"],"attempts":[30]})
        b=pd.DataFrame({"game_id":["g"],"team":["A"],"attempts":[31]})
        r,e,_=compare(a,b,["game_id","team"],["attempts"])
        self.assertEqual(r[0]["mismatches"],1)
        self.assertEqual(e.iloc[0].difference,-1)
if __name__=="__main__":unittest.main()
