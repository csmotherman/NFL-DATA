import unittest
import numpy as np
import pandas as pd
from qb_workload_scenarios import allocate_rank,rank_vector,collapse_ranks,OTHER
class QBWorkloadTests(unittest.TestCase):
    def test_new_chart_candidate_and_conservation(self):
        db=np.array([0,30,42,25]);ids=["new_qb","backup"];support=["old_qb","new_qb","backup",OTHER]
        h=np.tile([1.,0.,0.],(40,1))
        d=allocate_rank(db,ids,support,h,np.random.default_rng(42),"rank_scenarios")
        np.testing.assert_array_equal(d.sum(axis=1),db)
        self.assertEqual(d[:,0].sum(),0)
        self.assertGreater(d[:,1].sum(),.8*db.sum())
    def test_missing_backup_and_unlisted_mass(self):
        np.testing.assert_allclose(collapse_ranks(np.array([.8,.1,.1]),["q"]),[.8,0.,.2])
        np.testing.assert_allclose(rank_vector(pd.Series({"q":20,"backup":5,"other":5}),["q","backup"]),[2/3,1/6,1/6])
if __name__=="__main__":unittest.main()
