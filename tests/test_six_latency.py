"""The extension cannot affect decisions in the primary setting."""
from unittest import TestCase
import numpy as np
from src.six import gpu,service,latency
from src.six.evidence import START
from src.six.lang import compile_pair
from src.six.bench import policy

class Delay(TestCase):
    def test_equal_inactive(self):
        for sc in gpu.SCENES:
            for seed in [9004,9099]:
                a=gpu.policy_run(sc,seed,START,2)
                b=gpu.policy_run(sc,seed,START,4,opt=latency.options(cap=0.,low=.65*5.2))
                for x,y in zip(a,b):np.testing.assert_array_equal(x,y)
    def test_recovered_service_and_prefix(self):
        opt=latency.options(steady=9.8,trigger=7.,light=.97,medium=.9,slow=134.,cut=3.)
        for sc in gpu.SCENES:
            long=gpu.input_gpu(sc,9643)
            x=service.execute(long,policy('gpu',START,4,opt=opt))
            for j in (len(long[0])//2, len(long[0])//4):
                shorter=tuple(a[:j] for a in long)
                y=service.execute(shorter,policy('gpu',START,4,opt=opt))
                self.assertEqual(y['dispatch'],x['dispatch'][:j])
    def test_memory_is_explicit(self):
        with self.assertRaises(ValueError):gpu.policy_run('high',9511,START,4)
        with self.assertRaises(ValueError):gpu.policy_run('high',9511,START,4,opt=gpu.DEPLOY)
