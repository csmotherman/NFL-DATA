import unittest
import pandas as pd
from qb_availability_research import prepare_depth,prepare_injuries,select_candidates
class AvailabilityTests(unittest.TestCase):
    def test_future_chart_and_injury_excluded(self):
        d=prepare_depth(pd.DataFrame({"team":["A"]*3,"dt":["2025-09-01T12:00:00Z","2025-09-01T12:00:00Z","2025-09-09T12:00:00Z"],"pos_rank":[1,2,1],"pos_abb":["QB"]*3,"gsis_id":["P","Q","Q"]}))
        i=prepare_injuries(pd.DataFrame({"team":["A","A"],"week":[1,1],"gsis_id":["P","P"],"date_modified":["2025-09-02T12:00:00Z","2025-09-05T12:00:00Z"],"report_status":["Questionable","Out"]}))
        a,st=select_candidates(d,i,"A",1,pd.Timestamp("2025-09-04T12:00:00Z"))
        self.assertEqual(st,"ok");self.assertEqual(a[0]["id"],"P");self.assertEqual(a[0]["status"],"QUESTIONABLE")
        a,st=select_candidates(d,i,"A",1,pd.Timestamp("2025-09-06T12:00:00Z"))
        self.assertEqual(a[0]["id"],"Q");self.assertEqual(a[0]["status"],"UNKNOWN")
    def test_stale_chart(self):
        d=prepare_depth(pd.DataFrame({"team":["A"],"dt":["2025-09-01T12:00:00Z"],"pos_rank":[1],"pos_abb":["QB"],"gsis_id":["P"]}))
        i=pd.DataFrame()
        self.assertEqual(select_candidates(d,i,"A",1,pd.Timestamp("2025-09-10T12:00:00Z")),([],"stale_chart"))
if __name__=="__main__":unittest.main()
