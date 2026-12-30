"""Small, no-weights tests. All synthetic workloads here use development seeds."""
from unittest import TestCase
from itertools import combinations,product
import numpy as np
from src.six import splits as cfg
from src.six import gpu,cache,service
from src.six.evidence import choose,labels,examples,project,START
from src.six.lang import code,score,compile_pair,LIM
from src.six.semantic import allowed,ids,uniform,PROBES,LocalMap,Head,FREE,probes
from src.six.bench import utility,policy,winner
from src.six.reversal import contrasts,measure
from src.six.repair import choice
from src.six.stats import exact,holm,contrast
from src.six.returnrate import tracker
from src.six.tbt import interval_counts

class TestingProtocol(TestCase):
    def test_partitions(self):
        groups=[]
        for t in cfg.TASKS:
            for r in range(cfg.REPS):groups.extend(map(set,cfg.ranges(t,r)))
            for g in range(3):groups.extend(map(set,cfg.witnesses(t,g)))
            groups.extend([set(cfg.calibration(t)),set(cfg.confirmation(t))])
            from src.six.diagnostic import split
            for r in range(cfg.REPS):groups.extend(map(set,split(t,r)))
            self.assertTrue(set(cfg.confirmation(t,64))<=set(cfg.confirmation(t)))
        groups.extend([set(range(32000,32016)),set(range(38000,38048))])
        for a,b in combinations(groups,2):self.assertTrue(a.isdisjoint(b))
    def test_symmetric_test(self):
        self.assertEqual(exact([1,1,1,1]),.125)
        self.assertEqual(exact([0]*16),1.)
        self.assertEqual(exact([1]*16),2./65536)
        self.assertEqual(exact([1,1,0]),.5)
        np.testing.assert_allclose(holm([.01,.04,.025,.6]),[.04,.08,.075,.6])
        d=contrast(np.array([8,18,28,38.]),np.array([10,20,30,40.]))
        self.assertAlmostEqual(d['effect'],8.)
        self.assertEqual(d['positive'],4)
        z=contrast(np.ones((4,10)),np.full((4,10),2.),both=True)
        np.testing.assert_allclose(z['both_ci'],[50,50])
    def test_double_filter(self):
        v=np.zeros((2,2,2,10))
        v[...,0]=[[.9,.65],[.85,.83]]
        v[1,0,1,2]=1.01
        v[:,1,1,3]=.75
        self.assertEqual(choose(v),(1,0))
        self.assertEqual(winner(v[1].reshape(-1,10)),2)
        v[:,1,0,3]=1.
        self.assertEqual(choose(v),(0,0))
        v[...,2]=1.1
        self.assertEqual(winner(v[1].reshape(-1,10)),-1)
        self.assertEqual(choose(v),(0,0))
    def test_reversal_intervention(self):
        stats=np.zeros((2,2,2,10))
        stats[...,0]=[[.72,.92],[.81,.70]]
        dig=np.arange(8).reshape(2,2,2,1)
        grid=[list(q) for q in zip(*uniform(991,2))]
        ev=labels(stats,dig,grid)
        self.assertFalse(ev['stable'])
        self.assertEqual(len(ev['cross']),1)
        self.assertEqual(list(examples(grid,ev)[1][0]),grid[0]+grid[1])
        p=contrasts(stats)
        self.assertEqual([len(a) for a in p],[1,1])
        s=-utility(stats).mean(0)
        m=measure(s,p[0])[0];self.assertTrue(np.all(m[:3]==1.))
        self.assertEqual(measure(np.zeros_like(s),p[0])[0,0],.5)
        stats[1,1,1,0]=.99
        ev=labels(stats,dig,grid)
        self.assertFalse(ev['cross'])
        self.assertEqual([len(a) for a in contrasts(stats)],[0,0])
    def test_repeated_votes(self):
        stats=np.zeros((2,2,2,10));stats[...,0]=[[.6,.6],[.9,.9]]
        dig=np.zeros((2,2,2,1),int);dig[:,1]=1
        grid=[list(q) for q in zip(*uniform(223,2))]
        self.assertFalse(labels(stats,dig,grid)['stable'])
        dig[:,0,1,0]=2
        self.assertEqual(len(labels(stats,dig,grid)['stable']),1)
        stats[...,0]=1.
        self.assertFalse(labels(stats,dig,grid)['stable'])
    def test_regret_baselines(self):
        loss=np.array([[.8,1.1],[1.,.9]])
        bad=loss>1.
        y=np.stack([loss,loss,bad])
        score=np.stack([-loss,loss,np.zeros_like(loss)])
        v=choice(y,score)
        np.testing.assert_allclose(v[:,1],[0,.2,.1],atol=1e-14)
        np.testing.assert_allclose(v[:,5],[1.,0.,.5])
        np.testing.assert_allclose(v[:,8],[0,.5,.25])
        np.testing.assert_allclose(v,choice(y,score,np.array([[0,1,0,1]])))
        np.testing.assert_allclose(v[0,7],.85)
        q=choice(y,score[None,None])
        self.assertEqual(q.shape,(1,1,3,9))

class Language(TestCase):
    def test_closed_code(self):
        for s in ['xx','f(1)','gain ** cost','load[1]','a.b','room and gain','lambda x: 2','4.5','max(1,1,2)']:
            with self.assertRaises((ValueError,SyntaxError)):code(s)
        x=np.zeros(8);x[0]=2.;x[2]=.00000001
        def run(s):return score(code(s),x,np.empty(LIM))
        self.assertEqual(run('gain / cost'),0.)
        self.assertEqual(run('gain * 4 if gain > load else cost'),8.)
        self.assertEqual(run('max(0, cost - gain)'),0.)
        self.assertEqual(run('1 if cost > gain else -gain'),-2.)
        self.assertEqual(project(START[0],True).split()[-3:],START[0].split()[:3])
    def test_legal_distribution(self):
        self.assertEqual(len(FREE),8)
        for p in uniform(374,80):
            for s in p:
                z=ids(s)
                self.assertEqual(int(np.prod([len(allowed(z[:i])) for i in range(len(z))])),2809856)
    def test_suffix_barycenters(self):
        data=np.vstack([probes(),np.flip(probes(),axis=0)])
        h=LocalMap(data)
        for programs in uniform(43834,5):
            for role,s in enumerate(programs):
                z=ids(s)
                for i in range(len(z)):
                    q=z[:i]
                    avg=np.mean([h.vector(role,q+(a,)) for a in allowed(q)],axis=0)
                    np.testing.assert_allclose(avg,h.vector(role,q),atol=1.e-10)
                seq=code(s);v=np.empty(LIM)
                actual=[score(seq,c[:8],v)>(0. if role else score(seq,c[8:],v)) for c in data.T]
                np.testing.assert_allclose(h.raw(role,z),actual)
    def test_diagnostic_probe(self):
        from src.six.diagnostic import sensitivity
        pr=compile_pair(('gain - load','gain - room'))
        z=np.zeros((16,72));z[0,1::2]=1.
        np.testing.assert_allclose(sensitivity(pr,z,0),[1.,1.])
        np.testing.assert_allclose(sensitivity(pr,z,1),[0.,0.])
    def test_factors(self):
        grid=[list(q) for q in zip(*uniform(908,6))]
        u=np.arange(6)/10.
        cost1=np.stack([u[:,None]+u[None,:]]*2)
        h=Head();h.add([],[],grid,cost1)
        self.assertLess(np.abs(h.cross[:2]).max(),1e-10)
        self.assertGreater(np.abs(h.cross[2:]).max(),.0001)
        g=Head();cost2=cost1.copy();cost2[1]*=-1.
        g.add([],[],grid,cost2)
        self.assertLess(np.abs(g.cross).max(),1e-10)

class Meter(TestCase):
    def test_constant_trace(self):
        from src.six.metrology import window_metrics
        t=np.linspace(.01,8.01,401)
        data=[[u,10.+2.*u,2.,40] for u in t]
        aux=[[u+.005,2.,130.,115.,0,0,0] for u in t]
        d=dict(tokens=1000,elapsed=8.,power=dict(data=data,auxiliary=aux,integral_J=16.,delta_J=16.))
        result=window_metrics(d)
        self.assertEqual(result['above_limit'],0)
        for name in ('main','aux','counter'):self.assertAlmostEqual(result[name],16.)
        self.assertAlmostEqual(result['trimmed'],12.)
        d['power']['delta_J']=None
        self.assertIsNone(window_metrics(d)['above_limit'])
        self.assertIsNone(window_metrics(d)['counter'])

class Prefix(TestCase):
    def test_arrival_invariance(self):
        # Two unrelated futures must not alter decisions on an identical prefix.
        for sc in ['low','mid','high','burst','flash']:
            xs=gpu.input_gpu(sc,7308)
            cuts=[len(xs[0])//4,len(xs[0])//2,len(xs[0])-2]
            for p in (START,gpu.HAND):
                sim=service.execute(xs,policy('gpu',p))
                self.assertEqual(sum(k*c for k,c in enumerate(sim['decodes'])),127*len(xs[0]))
                counts=interval_counts(*xs,np.array(sim['dispatch']),np.array(list(gpu.ALT.values())))
                np.testing.assert_allclose(counts[0],sim['raw'][1:])
                for n in cuts:
                    part=service.execute(tuple(x[:n] for x in xs),policy('gpu',p))
                    self.assertEqual(part['dispatch'],sim['dispatch'][:n])
    def test_cache_prefix(self):
        opt=cache.DEPLOY
        for sc in cache.SCENES:
            data,prices=cache.input_cache(sc,6147)
            z=tracker(data,opt[8],opt[9])
            p=compile_pair(START)
            out=cache.simulate_cache(data,prices,2,p,opt,z,cache.DUMMY)
            actual=cache.base6(sc,6147)[1][0]
            self.assertLessEqual(out[1][0]-actual,.01+1e-10)
            for n in [32,73,121,198]:
                sub=tracker(data[:n],opt[8],opt[9])
                np.testing.assert_array_equal(z[:n],sub)
                res=cache.simulate_cache(data[:n],prices,2,p,opt,sub,cache.DUMMY)
                np.testing.assert_array_equal(out[2][:n],res[2])

if __name__=='__main__':
    import unittest
    unittest.main()
