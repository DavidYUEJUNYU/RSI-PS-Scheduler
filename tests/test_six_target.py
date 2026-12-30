"""Independent feasible-packing and temporal-order checks on synthetic inputs."""
import numpy as np
from unittest import TestCase
from src.six import pack
from src.six.lang import compile_pair
from src.six.semantic import uniform
class OnlinePacking(TestCase):
    def test_prefix(self):
        for s in pack.SCENES:
            items,cap=pack.synthetic(s,7789)
            for pair in [pack.EXPERT,*uniform(826,3)]:
                policy=compile_pair(pair)
                cost,r,idx,_,_=pack.pack6(items,cap,2,policy,pack.DUMMY)
                self.assertEqual(pack.valid(items,cap,idx),cost)
                self.assertLessEqual(r[0],cost)
                for n in (15,47,161):
                    a=pack.pack6(items[:n],cap,2,policy,pack.DUMMY)
                    np.testing.assert_array_equal(idx[:n],a[2])
    def test_defaults(self):
        for s in pack.SCENES:
            items,c=pack.synthetic(s,7790)
            for mode in [0,3,4]:
                bins=[];actions=[]
                for v in items:
                    options=[k for k,d in enumerate(bins) if d>=v]
                    if not options:
                        j=len(bins)
                        bins.append(c)
                    else:
                        select={0:min,3:min,4:max}[mode]
                        j=select(options,key=lambda k:bins[k] if mode!=3 else k)
                    actions.append(j);bins[j]-=v
                cost,_,steps,_,_=pack.pack6(items,c,mode,pack.EMPTY,pack.DUMMY)
                self.assertEqual(cost,len(bins))
                np.testing.assert_array_equal(steps,actions)
    def test_safety(self):
        for a in [[0,0],[2,0],[0]]:
            with self.assertRaises(AssertionError):pack.valid([60,90],100,a)
