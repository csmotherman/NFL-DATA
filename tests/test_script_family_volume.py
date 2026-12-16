import unittest
import numpy as np
import pandas as pd
from script_family_volume import aggregate,Profiles,metrics
class FamilyVolumeTests(unittest.TestCase):
    def test_conservation(self):
        e=pd.DataFrame({"draw":[0,0,1,1],"offense":["H","A","H","A"],"snaps":[5,7,8,4]})
        a=aggregate(e,2,np.array([3,4,5,1]),"H","A")
        np.testing.assert_array_equal(a,[[3,2,4,3],[5,3,1,3]])
        with self.assertRaises(ValueError):aggregate(e,2,np.array([6,4,5,1]),"H","A")
    def test_state_and_units_without_realized_labels(self):
        h=pd.DataFrame({"start_clock":[300,300],"start_field":[75,75],"start_lead":[-14,14],"db":[80,20],"scrim":[100,100],"start_team":["H","A"],"opponent":["A","H"],"game_id":["g","g"],"gameday":pd.to_datetime(["2025-09-01"]*2)})
        e=pd.DataFrame({"clock":[300,300],"field":[75,75],"lead":[-14,14],"offense":["H","H"]})
        a=Profiles(h).probability(e,"H","A")
        self.assertGreater(a["context"][0],a["context"][1])
        self.assertEqual(a["recent_share"][0],a["recent_share"][1])
        self.assertTrue(np.all((a["context_units"]>0)&(a["context_units"]<1)))
    def test_perfect_volume(self):
        y=np.array([30.,25.,35.,20.])
        r=metrics(np.tile(y,(4,1)),np.full(4,.25),y)
        self.assertEqual(r["family_crps"],0.)
        self.assertEqual(r["joint_energy"],0.)
if __name__=="__main__":unittest.main()
