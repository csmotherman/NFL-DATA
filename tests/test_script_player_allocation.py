import unittest
import numpy as np
import pandas as pd
from script_player_allocation import profile,truth_vector,allocate,ROLES,OTHER
class PlayerAllocationTests(unittest.TestCase):
    def test_mass_and_unknown_support(self):
        g=pd.DataFrame([{"game_id":i,"population":k,"actor_id":a,"opportunities":n} for i in ["g1","g2","g3"] for k,a,n in [("dropbacks","qb",30),("identified_targets","wr",20),("designed_rushes","rb",18)]])
        p={k:profile(g,["g1","g2","g3"],k) for k in ROLES}
        for name in ("fixed_share","shared_game"):
            out=allocate(np.array([0,20,40]),np.array([10,0,20]),p,np.random.default_rng(42),name)
            np.testing.assert_array_equal(out["dropbacks"][1].sum(axis=1),[0,20,40])
            np.testing.assert_array_equal(out["designed_rushes"][1].sum(axis=1),[10,0,20])
            self.assertTrue(np.all(out["identified_targets"][1].sum(axis=1)<=np.array([0,20,40])))
            self.assertEqual(out["dropbacks"][0][-1],OTHER)
        actual=pd.DataFrame([{"population":"dropbacks","actor_id":"new_qb","opportunities":25}])
        y=truth_vector(actual,"dropbacks",p["dropbacks"][0])
        self.assertEqual(y[-1],25)
        self.assertEqual(y.sum(),25)
if __name__=="__main__":unittest.main()
