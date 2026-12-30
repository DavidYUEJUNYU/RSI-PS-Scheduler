"""Protocol 12. No language model, network or hardware needed."""
from unittest import TestCase
from src.six import distill, rewrite, splits
from src.six.distill import DRAWS, LEARN, material, learning_rate, schedule
from src.six.semantic import FREE, allowed, ids
from src.six.composition import construct_flat, collect, Ledger
from src.six.evidence import START
import numpy as np

class DistillationProtocol(TestCase):
    def test_schedule(self):
        seen=set()
        for task in splits.TASKS:
            sets=[set(distill.fresh(task)),set(rewrite.fresh(task)),set(splits.confirmation(task))]
            for s in sets:
                self.assertFalse(s&seen)
                seen.update(s)
            for r in range(splits.REPS):
                data=schedule(task,r)
                self.assertEqual(data.shape,(24,8))
                for epoch in data.reshape(3,-1):
                    np.testing.assert_array_equal(np.sort(epoch),np.arange(DRAWS))
                for key in (distill.shuffle_seed(task,r),distill.draw_seed(task,r)):
                    self.assertNotIn(key,seen)
                    seen.add(key)
        self.assertAlmostEqual(learning_rate(0),.0015)
        self.assertAlmostEqual(learning_rate(23),.0003)
        self.assertTrue(np.all(np.diff(list(map(learning_rate,range(24))))<0))
    def test_prefix_labels(self):
        ledger=Ledger(collect('cache',1,START),START)
        rows=construct_flat(ledger,DRAWS,18367)
        record={'arms':{'joint':{'rows':rows},'independent':{'rows':rows}}}
        data={arm:material(START,record,arm) for arm in LEARN}
        src,seq,legal,target,digest=data['joint']
        self.assertNotEqual(digest,data['imitate'][-1])
        self.assertEqual(data['copy'][0],[START]*DRAWS)
        self.assertTrue(np.array_equal(legal,data['imitate'][2]))
        self.assertTrue(np.all(data['imitate'][3]<=target))
        self.assertGreater(target.sum(),data['imitate'][3].sum())
        for name in ('copy','imitate'):
            self.assertTrue((data[name][3].sum(-1)==1).all())
        for i,(rank,gate) in enumerate(src):
            for k,(example,selector) in enumerate([(rank,ledger.rank),(gate,ledger.gate(rank))]):
                v=ids(example)
                for j,p in enumerate(FREE):
                    pfx=v[:p]
                    valid=[x for x,ok in zip(allowed(pfx),selector.valid(pfx)) if ok]
                    self.assertEqual(list(np.flatnonzero(legal[i,k,j])),sorted(allowed(pfx)))
                    self.assertEqual(list(np.flatnonzero(target[i,k,j])),sorted(valid))
        # The teacher's allowed continuation must include the supervised token.
        rows[0]['possible'][0]=[0]*len(rows[0]['possible'][0])
        with self.assertRaises(AssertionError):material(START,record,'joint')
        with self.assertRaises(ValueError):material(START,record,'unknown')
