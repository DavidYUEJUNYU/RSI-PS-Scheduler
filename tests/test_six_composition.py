"""Exhaustive tests on reduced grammars + exact executor checks for the full one."""
import unittest
import numpy as np
from src.six.composition import (rankset,gateset,construct_flat,Ledger,collect,restrict,
                                  rngids,Bound,Prefix)
from src.six.semantic import uniform,ids,FREE,allowed,audit_rows
from src.six.lang import compile_pair,score,LIM
from src.six.evidence import START
from src.six import splits as cfg

class TestComposition(unittest.TestCase):
    def test_rankset_and_gateset(self):
        r=np.random.default_rng(711)
        val=r.integers(-1,2,size=(7,9)).astype(float)
        cond=r.random((5,9))>.5
        a=np.array([2,7,3,3,6]);b=np.array([0,2,1,4,5])
        strict=a>b
        idx=np.array([2,3,5,6,7,8])
        t=r.random(9)>.5
        for k in (0,2,len(a)):
            mask=rankset(val,cond,a[:k],b[:k],strict[:k])
            left,right=gateset(val>0,cond,idx[:k],t)
            self.assertEqual(mask.shape,(7,5,7))
            for i,j,m in np.ndindex(mask.shape):
                x=np.where(cond[j],val[i],val[m])
                ref=all(x[u]>x[v] or (x[u]==x[v] and u<v) for u,v in zip(a[:k],b[:k]))
                self.assertEqual(ref,mask[i,j,m])
                self.assertEqual(np.all((x[idx[:k]]>0)==t[idx[:k]]),left[i,j]&right[m,j])

    def test_restrict(self):
        p=np.array([.4,.1,.2,.3])
        np.testing.assert_allclose(restrict(p,[1,0,1,0]),[2/3,0,1/3,0])
        with self.assertRaises(AssertionError):restrict(p,np.zeros(4,dtype=bool))

    def test_programs_and_ties(self):
        st=np.zeros(LIM)
        for task in cfg.TASKS:
            data=collect(task,0,START)
            l=Ledger(data,START)
            seed=rngids(task,0)[1]
            draws=construct_flat(l,10,seed)
            audit_rows(draws,seed,10)
            for a,b in zip(draws[:10],draws[10:]):
                self.assertTrue(l.rank.accepts(ids(a['code'])))
                self.assertTrue(l.gate(a['code']).accepts(ids(b['code'])))
                self.assertEqual(l.misses((a['code'],b['code'])),0)
                for z,h in [(a,l.rank),(b,l.gate(a['code']))]:
                    v=ids(z['code'])
                    for j in FREE:
                        p=v[:j]
                        self.assertTrue(h.valid(p)[allowed(p).index(v[j])])
            # Verify independently against the same bounded language interpreter.
            for pair in [START,*uniform(6,7),(draws[0]['code'],draws[10]['code'])]:
                prog=compile_pair(pair)
                bad=0
                for i,j,win in zip(data['cuts'],data['cuts'][1:],data['winner']):
                    scores=[score(prog[0],v,st) if d or score(prog[1],v,st)>0 else -np.inf
                            for v,d in zip(data['values'][i:j],data['default'][i:j])]
                    bad+=int(i+np.argmax(scores)!=win)
                self.assertEqual(bad,l.misses(pair))
                self.assertEqual(l.rank.accepts(ids(pair[0])),l.misses([pair[0],START[1]])==0)
                self.assertEqual(l.independent.accepts(ids(pair[1])),l.misses([START[0],pair[1]])==0)

    def test_independent_failure(self):
        # Counterexample: old rank orders x over y, old margin vetoes y.
        # Two individually harmless rewrites can expose an untested combination.
        obs=np.array([[0.]*8,[.9,.2,.7,0,0,0,0,0],[.1,.9,.1,0,0,0,0,0]],float)
        a='gain + cost if gain > risk else gain + cost'
        b='gain - value if gain > risk else gain - value'
        c='value + risk if gain > risk else value + risk'
        d='gain + value if gain > risk else gain + value'
        data=dict(values=obs,default=np.array([True,False,False]),cuts=np.array([0,3]),winner=np.array([1]))
        l=Ledger(data,(a,b))
        self.assertEqual(l.misses((a,d)),0)
        self.assertEqual(l.misses((c,b)),0)
        self.assertEqual(l.misses((c,d)),1)
        self.assertTrue(l.independent.accepts(ids(d)))
        self.assertFalse(l.gate(c).accepts(ids(d)))

if __name__=='__main__':unittest.main()
