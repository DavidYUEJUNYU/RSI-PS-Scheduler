"""Toy enumeration checks the prefix-bound gradient and the leave-one-out baseline."""
import math
import unittest
from itertools import product
import numpy as np
from src.six.rollout import leave_one_out,path_stats,objective_np,GROUPS,ARMS,WIDTH
from src.six.semantic import allowed,ids,FREE
from src.six.composition import Bound
from src.six.rollout import trajectory,verify_trace
from src.six.semantic import uniforms,draw,line,FIXED

def logistic(x):return 1/(1+np.exp(-x))
def cases(w):
    # Action A chooses which valid token is needed at B. Both options at A are possible.
    p=logistic(w)
    # The two branches share the parameter with opposite signs, giving unlike future viability.
    z=np.array([logistic(0.2-1.3*w),logistic(-1.2+.45*w)])
    q=np.array([1.-p,p])
    bound=float(-q@np.log(z))
    return q,z,bound

class ToyPrefix(unittest.TestCase):
    def test_exact_expected_future_gradient(self):
        for t in (-2.,.19,1.6):
            h=1.e-5
            q,z,b=cases(t)
            self.assertLessEqual(-math.log(q@z),b+1e-12)
            q0,z0,v0=cases(t-h);q1,z1,v1=cases(t+h)
            gradient=(v1-v0)/(2*h)
            direct=(np.log(z0)-np.log(z1))/(2*h)
            log_der=(np.log(q1)-np.log(q0))/(2*h)
            expect=0.
            for i,j in product([0,1],repeat=2):
                pos=np.array([i,j])
                f=leave_one_out(np.array([[0.,-np.log(z[k])] for k in pos]))
                self.assertTrue((f[:,1]==0).all())
                expect+=q[i]*q[j]*np.mean(direct[pos]+f[:,0]*log_der[pos])
            self.assertAlmostEqual(expect,gradient,8)
            self.assertGreater(abs(gradient-q@direct),.01)
    def test_path_difference(self):
        z=np.array([[.15]*WIDTH,[.75]*WIDTH])
        p=path_stats(z)
        self.assertAlmostEqual(p['estimate'],(.15**WIDTH+.75**WIDTH)/2.)
        self.assertGreater(p['empirical_gap'],0.)
        self.assertAlmostEqual(path_stats(z[1:])['empirical_gap'],0.,10)
        self.assertAlmostEqual(objective_np(z,z,'future'),p['bound']/WIDTH)
        self.assertEqual(objective_np(z,z,'refresh'),objective_np(z,z,'static'))
    def test_teacher_can_be_reconstructed(self):
        class Rule:
            count=1
            def valid(self,seq):
                a=np.arange(len(allowed(seq)))
                return a!=1
            def accepts(self,c):
                return all(allowed(c[:i]).index(c[i])!=1 for i in FREE)
        class Ledger:
            rank=Rule()
            def gate(self,s):
                assert self.rank.accepts(ids(s))
                return self.rank
            def misses(self,p):return 0
        n=8;led=Ledger();b=Bound(led);samples=[]
        for j,row in enumerate(uniforms(147,n*2)):
            y=[];k=int(j>=n);meta={'role':k}
            guide=b.residual(k,samples[j-n]['code'] if k else None,0,0)
            for i,t in enumerate(FREE):
                a=allowed(y)
                z=b.restrict(meta,y,np.full(len(a),1./len(a)),guide)
                y.append(a[draw(z,row[i])])
                if t+1 in FIXED:y.append(FIXED[t+1])
            meta['code']=line(y)
            samples.append(meta)
        d=trajectory(samples)
        mass=verify_trace(led,d,147,n)
        self.assertEqual(mass.shape,(n,WIDTH))
        self.assertTrue((mass<1.).all() and (mass>0.).all())
        d['prob'][0,0,0]=0.
        with self.assertRaises(AssertionError):verify_trace(led,d,147,n)
