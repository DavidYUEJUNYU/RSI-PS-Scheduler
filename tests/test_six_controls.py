from unittest import TestCase
import numpy as np
from src.six.splits import *
from src.six.nolm import random_write,seeds,get_pairs
from src.six.semantic import Head,uniform
from src.six.challenge import matrices,scores_lm
from src.six.evidence import START

class Controls(TestCase):
    def test_flat_start_exact(self):
        for key in (7621,90103):
            h=Head()
            z=random_write(h,32,key)
            self.assertEqual([tuple(q) for q in get_pairs(z)],uniform(key,32))
            self.assertTrue(all(row['partner'] is None for row in z[:32]))
            self.assertEqual([z[i]['code'] for i in range(32)],[row['partner'] for row in z[32:]])
    def test_predictor_pair_shift(self):
        rng=np.random.default_rng(7381)
        h=Head()
        h.cross=rng.normal(size=h.cross.shape)
        grid=list(zip(*uniform(8122,8)))
        scores=matrices(h,grid)
        R,G=h.responses(grid)
        for a,b in ((0,4),(1,3),(7,4)):
            c,d=0,6
            observed=scores[a,c]+scores[b,d]-scores[b,c]-scores[a,d]
            expected=12.*np.mean((R[a]-R[b])*(G[c]-G[d])*h.weights())
            self.assertAlmostEqual(observed,expected)
        h.component='mask'
        z=scores_lm(np.zeros((8,8,15)),grid,h,1)
        np.testing.assert_allclose(np.repeat(z[:,0:1],8,axis=1),z)
    def test_true_same_budget(self):
        from src.six.diagnostic import split
        pool=[]
        for t in TASKS:
            groups=[*map(set,split(t,0)),set(calibration(t)),set(confirmation(t))]
            pool+=groups+[set(seeds(t,k)) for k in (True,False)]
        self.assertEqual(sum(map(len,pool)),len(set.union(*pool)))
        self.assertEqual((WIDTH*2+1)**2,169)
    def test_simple_arm(self):
        g=Head()
        rng=np.random.default_rng(215)
        g.cross=rng.normal(size=g.cross.shape)
        seq=random_write(g,6,795,START)
        for r in seq:
            self.assertEqual(r['partner'],START[1-r['role']])
        # Disable the conditional term. No change in the partner may then
        # influence token probabilities when prompts and random numbers match.
        g.component='mask'
        a=random_write(g,6,795,START)
        b=random_write(g,6,795,START[::-1])
        self.assertEqual([r['p'] for r in a],[r['p'] for r in b])
