import unittest
import numpy as np
import pandas as pd
from personnel_productivity import workload_features
class ProductivityTests(unittest.TestCase):
    def test_out_share_and_chart_features(self):
        h=pd.DataFrame({"actor_id":["a","b","a"],"opportunities":[8,4,4],"game_id":["g1","g1","g2"]})
        f=workload_features({"identified_targets":h},{"b":("WR",1),"c":("TE",1)},{"a"},{"a":"WR","b":"WR"})
        self.assertAlmostEqual(f["identified_targets_out_share"],.75)
        self.assertAlmostEqual(f["identified_targets_out_WR"],.75)
        self.assertAlmostEqual(f["identified_targets_chart_top_share"],.25)
        self.assertAlmostEqual(f["identified_targets_chart_unlisted_share"],.75)
        self.assertEqual(f["identified_targets_chart_return_count"],1)
        self.assertTrue(np.isnan(f["dropbacks_out_share"]))
    def test_missing_chart_not_zero(self):
        h=pd.DataFrame({"actor_id":["a"],"opportunities":[10],"game_id":["g1"]})
        f=workload_features({"dropbacks":h},{},set(),{"a":"QB"})
        self.assertTrue(np.isnan(f["dropbacks_chart_top_share"]))
        self.assertEqual(f["dropbacks_out_share"],0.)
if __name__=="__main__":unittest.main()
