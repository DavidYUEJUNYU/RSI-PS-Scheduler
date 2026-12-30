"""Does each predicted delay depend only on earlier arrivals? Matched causal checks."""
from unittest import TestCase
import numpy as np
from src.six import latency,gpu,service,accounting
from src.six.lang import compile_pair
from src.six.evidence import START

class Admission(TestCase):
    def try_case(self,data,flag):
        ref=gpu.simulate6(*data,0,gpu.EMPTY,gpu.PARAM,np.empty((1,4),np.int64),gpu.LIMITS,gpu.DUMMY)
        threshold=gpu.reference_times(data,ref,'main')
        opt=np.r_[latency.locked(),50.,flag]
        z=gpu.simulate6(*data,4,compile_pair(START),opt,ref[3],gpu.LIMITS,gpu.DUMMY,threshold)
        act,_=accounting.summary(data,z[2])
        a=z[3];tt=act[0]
        np.testing.assert_allclose(a[:,0]*1e-6,tt,atol=5.2e-7,rtol=1e-12)
        np.testing.assert_array_equal(a[:,2]+a[:,3],(tt-threshold>50.+1.e-8))
        np.testing.assert_array_equal(a[:,5:9].sum(0),np.bincount(data[2],weights=act[1],minlength=4))
        if not flag:self.assertTrue(np.all(a[:,3]==0))
        return threshold,z[2],a
    def test_causal_prefix(self):
        for sc in gpu.SCENES:
            data=gpu.input_gpu(sc,9845)
            for m in (0,1):
                entire=self.try_case(data,m)
                for size in (5,len(data[0])//2,len(data[0])-2):
                    p=tuple(x[:size].copy() for x in data)
                    origin=self.try_case(p,m)
                    for a,b in zip(entire,origin):np.testing.assert_allclose(a[:size],b,atol=1.e-8)
    def test_deep_queue(self):
        r=np.random.default_rng(9820)
        # Deep backlog. The true tail may depend on other currently waiting
        # jobs which haven't begun their prefill at the present clock time.
        t=4000.+np.cumsum(r.uniform(.2,3.,270))
        data=t,r.choice([256,512,1024],len(t)),r.integers(4,size=len(t))
        for flag in [0,1]:
            _,route,_=self.try_case(data,flag)
            other=service.execute(data,(START,4,'main',tuple(np.r_[latency.locked(),50.,flag])))
            np.testing.assert_array_equal(other['dispatch'],route)
