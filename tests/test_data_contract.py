import unittest
import pandas as pd
import numpy as np
from data_contract import normalize_teams,before_week,upcoming_games,net_pass_yards,rolling_weights
from pbp_features import aggregate_pbp, REQUIRED
from player_props import attach_injury_flags

class TestDataContracts(unittest.TestCase):
    def test_historic_keys_only(self):
        a=normalize_teams(pd.DataFrame({"team":["STL","SD","OAK"],"game_id":["STL","SD","OAK"]}))
        self.assertEqual(a.team.tolist(),["LA","LAC","LV"])
        self.assertEqual(a.game_id.tolist(),["STL","SD","OAK"])
    def test_week_cutoff(self):
        a=pd.DataFrame(dict(season=[2025,2026,2026],week=[18,13,14]))
        self.assertEqual(len(before_week(a,2026,14)),2)
    def test_kickoff_and_final(self):
        g=pd.DataFrame(dict(gameday=["2026-12-13"]*3,gametime=["13:00","16:25","20:20"],
                            home_score=[None,None,10],away_score=[None,None,9]))
        self.assertEqual(upcoming_games(g,"2026-12-13T19:00:00Z").index.tolist(),[1])
    def test_net_yards_and_weights(self):
        self.assertEqual(net_pass_yards(pd.Series([100,100]),pd.Series([10,-10])).tolist(),[90,90])
        frame=pd.DataFrame({"off_dropbacks":[20,40],"def_attempts":[15,35],"off_plays":[55,75]})
        self.assertEqual(rolling_weights("off_pass_epa_db",frame).tolist(),[20,40])
        self.assertEqual(rolling_weights("def_completion_rate_allowed",frame).tolist(),[15,35])
    def test_unknown_injuries_not_available(self):
        p=attach_injury_flags(pd.DataFrame({"player_id":["a"],"team":["A"]}),pd.DataFrame())
        self.assertEqual(p.availability_flag.item(),"UNKNOWN_INJURY_FEED")
        self.assertFalse(p.availability_ok.item())
    def test_pbp_scramble_and_kneel(self):
        rows=[]
        for i,(kind,epa,yards,scramble) in enumerate([("pass",1,20,0),("run",-1,2,1),("run",.5,12,0),("qb_kneel",-2,-1,0)]):
            rows.append(dict(game_id="g",play_id=i,season=2026,week=1,season_type="REG",posteam="A",defteam="B",
                             play_type=kind,epa=epa,yards_gained=yards,qb_scramble=scramble,down=1,yardline_100=15,wp=.5))
        a=aggregate_pbp(pd.DataFrame(rows))
        self.assertEqual(a.all_plays.item(),3)
        self.assertEqual(a.dropback_plays.item(),2)
        self.assertEqual(a.designed_run_plays.item(),1)
        self.assertAlmostEqual(a.all_epa_per_play.item(),.5/3)
        self.assertAlmostEqual(a.dropback_success_rate.item(),.5)

if __name__=="__main__":
    unittest.main()
