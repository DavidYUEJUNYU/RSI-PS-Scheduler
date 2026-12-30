"""Protocol 15. Equality to time-ordered stopping prefixes and full drain on known inputs."""
from unittest import TestCase
import numpy as np
from src.six import gpu,service,accounting,latency
from src.six.lang import compile_pair
from src.six.evidence import START

class Prefix(TestCase):
    def solve(self,data):
        base=gpu.simulate6(*data,0,gpu.EMPTY,gpu.PARAM,np.empty((1,4),np.int64),gpu.LIMITS,gpu.DUMMY)
        info=gpu.reference_times(data,base,'main',True)
        policy=np.r_[latency.locked(),50.,1.,1.]
        e,q,seq,u,_=gpu.simulate6(*data,4,compile_pair(START),policy,base[3],gpu.LIMITS,gpu.DUMMY,info)
        ledger=np.zeros((len(seq),4),np.int64)
        v=accounting.replay(*data,seq,gpu.LIMITS,ledger)
        n=len(seq);arrival=np.eye(4,dtype=np.int64)[data[2]].cumsum(0)
        diff=ledger.cumsum(0)-info[n:].reshape(n,4)-((127*arrival)//200)
        np.testing.assert_array_equal(ledger,u[:,5:9])
        np.testing.assert_array_equal(np.maximum(diff,0).sum(1),u[:,10])
        np.testing.assert_array_equal((u[:,10]>0)|(u[:,2]>0),u[:,9])
        np.testing.assert_allclose(v[0]*1.e6,u[:,0],rtol=0,atol=.52)
        np.testing.assert_array_equal(u[:,2],v[0]-info[:n]>50.+1.e-8)
        if not u[:,2].any():self.assertLessEqual(q[0]-base[1][0],50.+1.e-7)
        if not u[-1,10]:self.assertTrue(np.all(q[1:]-base[1][1:]<=.005+1.e-10))
        return (seq,u,info[:n],info[n:].reshape(n,4))
    def test_prefix_identity(self):
        for s in gpu.SCENES:
            data=gpu.input_gpu(s,9895)
            seq=self.solve(data)
            for n in (3,len(data[0])//3,len(data[0])-4):
                part=tuple(x[:n].copy() for x in data)
                for a,b in zip(seq,self.solve(part)):
                    np.testing.assert_array_equal(a[:n],b)
            e=service.execute(data,(START,4,'main',tuple(np.r_[latency.locked(),50.,1.,1.])))
            np.testing.assert_array_equal(e['dispatch'],seq[0])
    def test_tiny_and_congested_prefix(self):
        r=np.random.default_rng(9950)
        for count in [1,10,323]:
            t=np.cumsum(r.uniform(.01,5.,count))+4000.
            self.solve((t,r.choice([256,512,1024],count),r.integers(4,size=count)))
