import unittest
import numpy as np
from src.six.fixed_tokens import END,counts

class FixedLength(unittest.TestCase):
    def test_first_stop_included_but_tail_does_not_change_prefix(self):
        a,b=END
        y=np.array([[a,a,b],[1,2,b],[3,4,5],[3,b,6],[a,1,1]])
        base=np.array([[a,1,1],[1,2,3],[3,4,5],[3,b,6],[b,1,1]])
        v=counts(y,base)
        self.assertEqual(v,dict(requests=5,positions=15,stopped=4,stopped_first=2,
                                ended_before_last=3,after_stop=5,up_to_first_stop=10,
                                exact_all=2,exact_to_stop=3,exact_positions=11,
                                unchanged_neighbors=2,neighbors=10))

    def test_no_stop_and_unequal_lengths(self):
        z=np.array([[3,2,1],[2,1,2]])
        r=counts(z,z)
        self.assertEqual((r['after_stop'],r['stopped'],r['exact_all']),(0,0,2))
        with self.assertRaises(ValueError):counts(z,z[:,:1])
        with self.assertRaises(ValueError):counts(z[:,:0],z[:,:0])
