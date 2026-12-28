"""Sanity tests for supplemental experiments, independent of the participant data and model."""
from unittest import TestCase
from itertools import product
import numpy as np
from src.direction5 import violations,grammar,clean_forms,bank
from src.study5 import archived,TASKS
from src.experiment import load
from src.sim import ROOT
from condition5 import normalize,SEEDS

class DirectionTests(TestCase):
    def test_enumeration(self):
        forms=list(grammar())
        self.assertEqual(len(set(forms)),216)
        self.assertEqual(len(clean_forms()),20)
        self.assertFalse(any(violations('gain + value - risk')))
        self.assertEqual(violations('gain + risk * value')[-1],4)
        self.assertTrue(violations('value - cost + risk')[-1]>0)
        self.assertEqual(len(set(product(clean_forms(),repeat=2))),400)

    def test_normalization(self):
        u=np.log(np.arange(1,21,dtype=float)/300)
        x,y=normalize([list(u),list(u[::-1])])
        self.assertAlmostEqual(x.sum(),1)
        self.assertAlmostEqual(y.sum(),1)
        self.assertAlmostEqual(x[-1]/x[0],20)
        self.assertAlmostEqual(float(np.outer(x,y).sum()),1)
        self.assertTrue(np.allclose(x,y[::-1]))
        self.assertRaises(AssertionError,normalize,[[0.]*20]*2)

    def test_serialized_rows(self):
        row={'raw':(0.,.1,1e-30),'n':504}
        self.assertEqual(archived(row),{'raw':[0.,.1,1e-30],'n':504})
        self.assertRaises(ValueError,archived,{'cost':float('nan')})

    def test_condition_disjoint(self):
        past=set(i for block in TASKS.values() for i in block)
        from src.direction5 import TARGETS
        for block in list(TARGETS.values())+list(SEEDS.values()):
            self.assertFalse(past.intersection(block))
            past.update(block)

    def test_rebuild_first_rep(self):
        notes={'direction':[],'ordinary':[]}
        state=None
        for step in range(1,9):
            z=load(ROOT/'study5'/'direction'/'source'/'rounds'/f'00_{step:02d}.json')
            if state:self.assertEqual(state,z['before'])
            state=z['after']
            b=bank({(x['i'],x['j']):x for x in z['cells']},z['rows'],notes,step)
            for field in ('new','replay'):
                self.assertEqual(len(b['ordinary'][field]),len(b['direction'][field]))
                for arm in notes:self.assertEqual(b[arm][field],z['labels'][arm][field])
