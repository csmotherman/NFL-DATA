import unittest
import numpy as np
import pandas as pd
from script_touchdown_allocation import Composition,allocate_td,VECTOR
class TouchdownTests(unittest.TestCase):
    def test_exact_score_composition(self):
        h=pd.DataFrame([dict(kind="continuation",points_for=7.,points_against=0.,snaps=5.,**dict(zip(VECTOR,[1,0,0,0,0,0]))),
                        dict(kind="continuation",points_for=7.,points_against=0.,snaps=1.,**dict(zip(VECTOR,[0,0,1,0,0,0])))])
        m=Composition(h);rng=np.random.default_rng(3)
        self.assertEqual(m.draw("continuation",7,0,5,rng).sum(),1)
        np.testing.assert_array_equal(m.draw("continuation",7,0,0,rng),[0,0,1,0,0,0])
        np.testing.assert_array_equal(m.draw("continuation",3,0,5,rng),np.zeros(6))
        np.testing.assert_array_equal(m.draw("opening",7,0,0,rng),np.zeros(6))
        self.assertEqual(m.fallback,1)
    def test_capacity_and_shortfall(self):
        rng=np.random.default_rng(4)
        d,missing=allocate_td([2,0,1],5,rng)
        np.testing.assert_array_equal(d,[2,0,1])
        self.assertEqual(missing,2)
        d,missing=allocate_td([2,0,1],2,rng)
        self.assertEqual(d.sum(),2)
        self.assertEqual(missing,0)
if __name__=="__main__":unittest.main()
