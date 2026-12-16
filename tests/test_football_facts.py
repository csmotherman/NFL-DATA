import unittest
import numpy as np
import pandas as pd
from football_facts import features,CORE
from football_research import build_panel

def fixture():
    rows=[]
    for i,(kind,epa,depth,scramble) in enumerate([("pass",1.,10,0),("pass",-1.,None,0),("run",2.,None,1),("run",None,None,0),("run",0.,None,0)]):
        r=dict.fromkeys(CORE,None)
        r.update(game_id="2025_01_A_B",play_id=i,season=2025,week=1,season_type="REG",posteam="A",defteam="B",
                 play_type=kind,qb_kneel=int(i==4),qb_spike=0,qb_dropback=int(kind=="pass" or scramble),qb_scramble=scramble,
                 pass_attempt=int(kind=="pass" and i==0),sack=int(i==1),receiver_player_id="WR" if i==0 else None,
                 passer_player_id="QB" if kind=="pass" or scramble else None,rusher_player_id="RB" if i==3 else None,
                 complete_pass=int(i==0),field_goal_attempt=0,epa=epa,qb_epa=epa,air_yards=depth,yards_gained=10,
                 down=1,ydstogo=10,yardline_100=60,score_differential=0,half_seconds_remaining=500,pass_location="middle",
                 is_motion=True if i==0 else None,n_blitzers=0 if i==0 else None)
        rows.append(r)
    return pd.DataFrame(rows)

class FactsTests(unittest.TestCase):
    def test_denominators(self):
        f=features(fixture())
        def get(metric,split="all"):
            return f.loc[f.role.eq("team")&f.metric.eq(metric)&f.split.eq(split)].iloc[0]
        self.assertEqual(get("epa_per_play").eligible,4)
        self.assertEqual(get("epa_per_play").denominator,3)
        self.assertAlmostEqual(get("epa_per_play").value,2/3)
        self.assertEqual(get("dropback_epa").denominator,3)
        self.assertEqual(get("completion_rate").denominator,1)
        self.assertEqual(get("target_epa","medium_10_19_middle").denominator,1)
        self.assertEqual(get("designed_rush_epa").denominator,0)
        self.assertTrue(np.isnan(get("designed_rush_epa").value))
        self.assertEqual(get("is_motion_rate").denominator,1)
        self.assertEqual(get("blitz_rate").value,0)
        self.assertEqual(get("blitz_rate").eligible,3)
    def test_qb_scramble_actor_and_conflict(self):
        p=fixture()
        p.loc[2,"passer_player_id"]=None
        p.loc[2,"rusher_player_id"]="QB"
        f=features(p)
        q=f.loc[f.role.eq("qb")&f.player_id.eq("QB")&f.metric.eq("dropback_epa")&f.split.eq("all")].iloc[0]
        self.assertEqual(q.eligible,3)
        self.assertAlmostEqual(q.value,2/3)
        q=f.loc[f.role.eq("qb")&f.player_id.eq("QB")&f.metric.eq("scramble_rate")&f.split.eq("all")].iloc[0]
        self.assertAlmostEqual(q.value,1/3)
        p.loc[2,"passer_player_id"]="OTHER"
        f=features(p)
        q=f.loc[f.role.eq("qb")&f.metric.eq("dropback_epa")&f.split.eq("all")]
        self.assertEqual(q.eligible.sum(),2)
        self.assertFalse(q.player_id.eq("OTHER").any())
    def test_duplicate_plays_fail(self):
        p=fixture()
        with self.assertRaises(ValueError):features(pd.concat([p,p]))
    def test_prior_only_panel(self):
        rows=[];games=[]
        for w,n,d in [(1,10,10),(2,90,30),(3,9999,100)]:
            gid=f"g{w}"
            rows.append(dict(game_id=gid,season=2025,week=w,team="A",opponent_team="B",role="team",metric="epa_per_play",split="all",numerator=n,denominator=d))
            games.append(dict(game_id=gid,home_team="A",away_team="B",home_score=20,away_score=10,gameday=f"2025-09-{w*7:02}"))
        p=build_panel(pd.DataFrame(rows),pd.DataFrame(games))
        x=p.loc[p.week.eq(3)&p.window.eq(3)].iloc[0]
        self.assertEqual(x.past_value,2.5)
        self.assertEqual(x.past_denominator,40)
if __name__=="__main__":unittest.main()
