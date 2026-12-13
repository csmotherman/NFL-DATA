import unittest
import pandas as pd
from data_inventory import inspect

class InventoryTests(unittest.TestCase):
    def test_conditional_coverage_and_zero(self):
        data=pd.DataFrame({"play_type":["pass","pass","run"],"qb_scramble":[0,0,0],
                           "receiver_player_id":["x","y",None],"air_yards":[0,None,None],
                           "mystery":[1,2,3]})
        rows={r["field"]:r for r in inspect(data,"pbp",2025,{"air_yards":"source definition"})}
        self.assertEqual(rows["air_yards"]["eligible_rows"],2)
        self.assertEqual(rows["air_yards"]["eligible_coverage"],.5)
        self.assertEqual(rows["air_yards"]["zero_count"],1)
        self.assertEqual(rows["air_yards"]["source_definition"],"source definition")
        self.assertEqual(rows["mystery"]["model_role"],"quarantine")
    def test_zero_eligible_is_not_zero_coverage(self):
        d=pd.DataFrame({"play_type":["run"],"air_yards":[None]})
        r=next(x for x in inspect(d,"pbp",2025) if x["field"]=="air_yards")
        self.assertIsNone(r["eligible_coverage"])
if __name__=="__main__":unittest.main()
