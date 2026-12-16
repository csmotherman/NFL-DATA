import unittest
import pandas as pd
from player_opportunity_research import opportunity_ledger,previous_workload,UNTARGETED,UNKNOWN
from test_football_facts import fixture
class OpportunityTests(unittest.TestCase):
    def test_population_partition(self):
        p=fixture()
        p.loc[0,"receiver_player_id"]=None
        p.loc[2,"passer_player_id"]=None
        p.loc[2,"rusher_player_id"]="QB"
        f,a=opportunity_ledger(p)
        db=f.loc[f.population.eq("dropbacks")]
        self.assertEqual(db.opportunities.sum(),3)
        self.assertEqual(db.actor_id.tolist(),["QB"])
        pa=f.loc[f.population.eq("analytical_pass_attempts")]
        self.assertEqual(pa.actor_id.tolist(),[UNTARGETED])
        self.assertEqual(pa.opportunities.sum(),1)
        self.assertTrue(f.loc[f.population.eq("identified_targets")].empty)
        self.assertEqual(f.loc[f.population.eq("designed_rushes"),"opportunities"].sum(),1)
    def test_workload_current_new_player_is_other(self):
        rows=[];games=[]
        for w in range(1,5):
            gid=f"g{w}"
            rows.append(dict(game_id=gid,team="A",opponent_team="B",season=2025,week=w,population="dropbacks",actor_id="OLD" if w<4 else "NEW",opportunities=30))
            games.append(dict(game_id=gid,gameday=f"2025-09-{w*7:02}"))
        z=previous_workload(pd.DataFrame(rows),pd.DataFrame(games))
        self.assertEqual(len(z),2)
        self.assertTrue(z.other_actual_share.eq(1).all())
if __name__=="__main__":unittest.main()
