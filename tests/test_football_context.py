import unittest
import pandas as pd
from football_context_research import pace_facts,lag_profiles,PACE_COLUMNS
class ContextTests(unittest.TestCase):
    def test_clock_no_bridge(self):
        rows=[]
        for i,(kind,clock,team,qtr,drive) in enumerate([("pass",3600,"A",1,1),("run",3570,"A",1,1),("no_play",3550,None,1,1),("pass",3530,"A",1,1),("run",2700,"A",2,1),("run",2670,"B",2,2)]):
            r=dict.fromkeys(PACE_COLUMNS,None)
            r.update(game_id="g",play_id=i,season=2025,week=1,season_type="REG",posteam=team,defteam="B" if team=="A" else "A" if team=="B" else None,
                     play_type=kind,qb_kneel=0,qb_spike=0,qb_dropback=int(kind=="pass"),qb_scramble=0,pass_attempt=int(kind=="pass"),sack=0,complete_pass=0,
                     field_goal_attempt=0,down=1,fixed_drive=drive,qtr=qtr,game_seconds_remaining=clock,half_seconds_remaining=500,score_differential=0)
            rows.append(r)
        x=pace_facts(pd.DataFrame(rows)).set_index("team")
        self.assertEqual(x.loc["A","regulation_snaps"],4)
        self.assertEqual(x.loc["A","clock_intervals"],1)
        self.assertEqual(x.loc["A","clock_seconds"],30)
        self.assertEqual(x.loc["B","clock_intervals"],0)
    def test_same_week_and_future_exclusion(self):
        d=pd.DataFrame([dict(game_id=f"g{i}",team="A",season=2025,week=w,gameday=pd.Timestamp(day),num=n,den=10) for i,(w,day,n) in enumerate([(1,"2025-09-01",10),(2,"2025-09-07",20),(2,"2025-09-08",999),(3,"2025-09-15",100)])])
        f=lag_profiles(d,[("metric","num","den",1)],windows=(3,)).set_index("game_id")
        self.assertEqual(f.loc["g2","metric_3"],1.)
        self.assertEqual(f.loc["g1","metric_3"],1.)
if __name__=="__main__":unittest.main()
