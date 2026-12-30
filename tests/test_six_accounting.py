"""Compare the queue accounting against the independent physical tape and main simulator."""
from unittest import TestCase
import numpy as np
from src.six import gpu,service,accounting
from src.six.evidence import START

class Accounting(TestCase):
    def test_physical_tapes(self):
        for m,p in [(2,START),(0,START),(1,gpu.HAND)]:
            for s in gpu.SCENES:
                seed=9723;data=gpu.input_gpu(s,seed)
                e,h,r,_,_=gpu.policy_run(s,seed,p,m)
                a,b=accounting.summary(data,r)
                tape=service.tape(data,r,gpu.LIMITS)
                np.testing.assert_allclose(np.r_[e,h],b,rtol=1e-10,atol=1.e-7)
                np.testing.assert_allclose(np.r_[tape['service_E1000'],tape['raw']],b,rtol=1e-9,atol=1.e-7)
                np.testing.assert_array_equal(tape['decodes'],a[2])
                self.assertAlmostEqual(tape['active_s'],a[6]+a[7],places=7)
                self.assertAlmostEqual(tape['active_J'],a[4]+a[5]+(a[6]+a[7])*gpu.IDLE,places=6)
                self.assertTrue((a[1]>=0).all() and (a[1]<=127).all())
    def test_small_trace(self):
        t=np.array([10.,20.,200.])
        l=np.array([256,1024,512])
        g=np.array([0,2,3]);r=np.array([0,0,1])
        q,h=accounting.summary((t,l,g),r)
        self.assertEqual(q[1].tolist(),[1,0,0])
        self.assertEqual(q[2].sum(),255)
        self.assertAlmostEqual(q[3],240.*gpu.IDLE)
        self.assertAlmostEqual(h[2],1/127)
        for f,n in zip(accounting.NAMES,accounting.differences(q,q,h)):
            if f in accounting.NAMES[8:18]:self.assertEqual(n,0)
