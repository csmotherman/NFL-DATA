import unittest
import numpy as np
import pandas as pd
from injury_workload_research import known_out,redistribute,historical_alternative,distribution
class InjuryWorkloadTests(unittest.TestCase):
    def test_future_update_excluded(self):
        i=pd.DataFrame({"team":["A"]*3,"week":[1]*3,"gsis_id":["P","P","Q"],"date_modified":pd.to_datetime(["2025-09-01T12:00:00Z","2025-09-05T12:00:00Z","2025-09-01T12:00:00Z"],utc=True),"report_status":["OUT","QUESTIONABLE","DOUBTFUL"]})
        self.assertEqual(known_out(i,"A",1,pd.Timestamp("2025-09-04T12:00:00Z")),{"P"})
        self.assertEqual(known_out(i,"A",1,pd.Timestamp("2025-09-06T12:00:00Z")),set())
    def test_arrow_backed_unknown_and_conflicting_statuses(self):
        i=pd.DataFrame({"team":["A"]*4,"week":[1]*4,"gsis_id":["P","Q","Q","R"],"date_modified":pd.to_datetime(["2025-09-01T12:00:00Z"]*4,utc=True),"report_status":["OUT","OUT","QUESTIONABLE",None]})
        i["gsis_id"]=i.gsis_id.astype("string[pyarrow]")
        i["report_status"]=i.report_status.astype("string[pyarrow]")
        self.assertEqual(known_out(i,"A",1,pd.Timestamp("2025-09-04T12:00:00Z")),{"P"})
    def test_redistribution_and_role_history(self):
        base=distribution(pd.Series({"P":80,"Q":20}),["P","Q"])
        removed=np.array([True,False,False])
        q=redistribute(base,removed)
        self.assertAlmostEqual(q.sum(),1.)
        self.assertLess(q[0],.01)
        self.assertGreater(q[1],base[1])
        h=pd.DataFrame({"game_id":["g1","g1","g2"],"actor_id":["P","Q","Q"],"opportunities":[8,2,10]})
        alt,n=historical_alternative(h,["P","Q"],removed)
        self.assertEqual(n,1)
        self.assertAlmostEqual(alt.sum(),1.)
if __name__=="__main__":unittest.main()
