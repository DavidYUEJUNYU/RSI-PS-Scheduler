import unittest
import numpy as np

from src.six.first_error import first, pick, summary, STEPS, DS,LABELS,DRAWS,MEASURES
from src.six.semantic import ids,FREE,allowed

S1='risk - cost if gain > room else past * value'
S2='load + past if loss > cost else gain - value'

def sample(code):
    s=ids(code)
    return dict(code=code,p=[[1./len(allowed(s[:i]))]*len(allowed(s[:i])) for i in FREE])

class Restriction:
    def __init__(self,which,code):self.which=which;self.code=ids(code)
    def valid(self,prefix):
        opts=allowed(prefix)
        a=np.ones(len(opts),dtype=bool)
        if self.which==len(prefix):a[opts.index(self.code[len(prefix)])]=False
        return a

class TestFirstFailure(unittest.TestCase):
    def test_count_only_first_failure(self):
        class Example:
            def __init__(self,r,g):
                self.rank=Restriction(r,S1);self.guard=Restriction(g,S2)
            def gate(self,c):
                if c!=S1:raise AssertionError()
                return self.guard
        pos,h=first(Example(2,0),sample(S1),sample(S2))
        self.assertEqual(pos,2)
        self.assertAlmostEqual(h.sum(),1./7.)
        pos,h=first(Example(-1,10),sample(S1),sample(S2))
        self.assertEqual(pos,15)
        self.assertAlmostEqual(h.sum(),1./7.)
        self.assertEqual(first(Example(-1,-1),sample(S1),sample(S2))[0],STEPS)
    def test_identical_rank_and_signed_gate(self):
        z=np.array([[2.,2.,4.,1.,3.],[1.,2.,0.,-1.,0.],[0.,0.,2.,3.,0.]])
        q=pick.py_func(z,np.array([False,True,False,False,True]),
                       np.array([0,3,5]),np.array([0,0]),np.array([1,2]))
        self.assertEqual(q.tolist(),[[0,4],[2,4]])
    def test_survival_and_recovered_decisions(self):
        def example():
            stages=np.full((len(DS),DRAWS),STEPS,dtype=int)
            stages[:,:3]=[0,4,12]
            lost=np.zeros_like(stages)
            lost[:,1:3]=1
            counts=np.zeros((2,len(LABELS),DRAWS,len(MEASURES)),dtype=int)
            counts[...,4:6]=7
            return dict(at=stages,lost=lost,mass=np.zeros((*stages.shape,STEPS)),n=10,nobs=[7,7],counts=counts)
        q=summary([example() for _ in range(16)])
        r=q['prefix']['joint']
        self.assertEqual(r['same'],(DRAWS-2)*16)
        self.assertEqual(r['rescued'],16)
        self.assertAlmostEqual(np.prod(1.-np.asarray(r['conditional'])),(DRAWS-3)/DRAWS)
        self.assertEqual(q['held']['main']['states'],112)
