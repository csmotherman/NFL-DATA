import unittest
import numpy as np
import pandas as pd
from personnel_redistribution import base_distribution,remove_out,same_position,chart_at,chart_adjust,prior,OTHER

class PersonnelTests(unittest.TestCase):
    def test_position_transfer(self):
        p=np.array([.4,.2,.3,.1]);removed=np.array([True,False,False,False])
        pos=np.array(["WR","WR","TE","UNKNOWN"])
        a=remove_out(p,removed);b=same_position(p,removed,pos)
        self.assertAlmostEqual(b.sum(),1)
        self.assertLess(b[0],.001)
        self.assertGreater(b[1],a[1])
        self.assertLess(b[2],a[2])
    def test_chart_cutoff_and_return(self):
        d=pd.DataFrame({"team":["A","A"],"dt":pd.to_datetime(["2026-10-01","2026-10-03"],utc=True),"gsis_id":["old","future"],"position":["TE","TE"],"rank":[1,1]})
        c,status=chart_at(d,"A",pd.Timestamp("2026-10-02",tz="UTC"))
        self.assertEqual(c,{"old":("TE",1)})
        self.assertEqual(status,"ok")
        ids=["recent","old",OTHER]
        b=base_distribution(pd.Series({"recent":30}),["recent"],ids)
        h=pd.DataFrame({"game_id":["a","b","a","b"],"actor_id":["old","old","recent","recent"],"opportunities":[8,8,12,12]})
        q=chart_adjust(b,ids,c,np.array(["TE","TE","UNKNOWN"]),h,["recent"],np.array([False,False,False]))
        self.assertGreater(q[1],b[1])
        self.assertAlmostEqual(q.sum(),1)
        self.assertEqual(chart_at(d,"A",pd.Timestamp("2026-10-20",tz="UTC"))[1],"stale")
    def test_strict_history(self):
        x=pd.DataFrame({"season":[2026,2026,2026],"week":[4,5,6],"gameday":pd.to_datetime(["2026-10-01","2026-10-02","2026-10-03"])})
        self.assertEqual(prior(x,2026,5,pd.Timestamp("2026-10-04")).week.tolist(),[4])
if __name__=="__main__":unittest.main()
