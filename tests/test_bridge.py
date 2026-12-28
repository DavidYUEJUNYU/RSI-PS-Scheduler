import unittest
from itertools import combinations
from collections import Counter
from unittest.mock import patch
from src.probes5 import exact
from src.safe5 import cache,calc,router
from src.domains import baseline,stream
from src.policy5 import expression,check_batch
from src.study5 import uniform,DRAWS,flip,holm,HAND,choose
from src.train5 import label,history
from src.experiment import idof
from src.sim import simulate,BASE,arrivals

class Fifth(unittest.TestCase):
    def test_pair_sampling_exact(self):
        v=[2,1,0,0,1,2,0]
        for k in range(8):self.assertEqual(exact(v,k),Counter(sum(s) for s in combinations(v,k)))
        self.assertRaises(ValueError,exact,v,9)
        self.assertEqual(exact([-1,0,2],2),Counter([-1,1,2]))

    def test_noise_and_grammar(self):
        batch=uniform(230)
        check_batch(batch,230,DRAWS)
        self.assertEqual(len(batch),2*DRAWS)
        self.assertRaises(ValueError,expression,[1,4,2,5,2])
        self.assertRaises(ValueError,expression,[1,4,0,5,99])
        batch[2]['code']='unrelated'
        self.assertRaises(AssertionError,check_batch,batch,230,DRAWS)

    def test_exact_permutation(self):
        self.assertAlmostEqual(flip([1.]*4),.125)
        self.assertAlmostEqual(flip([-1.]*4),.125)
        self.assertEqual(flip([1.,-1.]),1.)
        self.assertEqual(flip([0]*10),1.)
        self.assertEqual(holm({'a':.01,'b':.012,'c':.5}),{'a':.03,'b':.03,'c':.5})

    def test_cache_budget_per_prefix(self):
        # The implementation asserts the invariant after every reference, including hit paths.
        for scene in ['scan','switch','mixed','drift','longscan']:
            for seed in range(5):
                for p in (HAND,['risk + cost','cost'],['gain','value - risk']):
                    a=cache(p,scene,seed,check=True)
                    b=baseline('cache',scene,seed)
                    self.assertLessEqual(a[1][0]-b[1][0],.01)
                    self.assertEqual(a[2],b[2])

    def test_cache_adversarial(self):
        # Adversarial repeats and a change in locality. Compare reference to an independent list LRU.
        keys=tuple(list(range(13))*10+list(range(40,66))*9+[i%5 for i in range(62)])
        costs=[1+(i%4) for i in range(96)]
        hit=[]; lru=[]
        for x in keys:
            hit.append(x in lru)
            if x in lru:lru.remove(x)
            elif len(lru)==12:lru.pop(0)
            lru.append(x)
        with patch('src.safe5.stream',return_value=(keys,costs)):
            a=cache(['cost + risk','value'],'unused',0,check=True)
            self.assertLessEqual(round(a[1][0]*len(keys)),hit.count(False)+int(.01*len(keys)))
            b=cache(HAND,'unused',0,limit=0,check=True)
            self.assertAlmostEqual(b[1][0],hit.count(False)/len(keys))

    def test_row_accounting(self):
        for task,scene in [('gpu','burst'),('gpu','low'),('cache','hot')]:
            ref=baseline(task,scene,4278)
            obs=calc(task,HAND,scene,4278)
            self.assertEqual(ref[2],obs['n'])
            tol=[.01] if task=='cache' else [50]+[.005]*4
            self.assertEqual(obs['limits'],[(a-b)/d for a,b,d in zip(obs['raw'],ref[1],tol)])
        self.assertEqual(calc('gpu',['0 * gain','value'],'low',4390),calc('gpu','base','low',4390))

    def test_no_future_arrivals(self):
        trace=arrivals('burst',4233)
        n=len(trace)//2
        partial,full=[],[]
        with patch('src.sim.arrivals',return_value=trace[:n]):
            simulate(BASE,'burst',4233,audit=partial,router=router(HAND))
        simulate(BASE,'burst',4233,audit=full,router=router(HAND))
        self.assertEqual(partial,full[:n])
        keys,costs=stream('switch',4330);act=[]
        def actions(x):
            act.append(list(x))
        with patch('src.safe5.signature',side_effect=actions):
            cache(HAND,'switch',4330,check=True)
            with patch('src.safe5.stream',return_value=(keys[:155],costs)):
                cache(HAND,'switch',4330,check=True)
        self.assertEqual(act[0][:155],act[1])

    def test_labels_rehearsal(self):
        def rec(i,j):
            s={'cost':i+j*.1,'risk':0,'sig':str((i,j))}
            return dict(A=s,B=s,all=s)
        mat={(i,j):rec(i,j) for i in range(5) for j in range(5)}
        b=uniform(123)
        z=b[:4]+b[DRAWS:DRAWS+4]
        book=[]
        for step in range(1,5):
            pairs,cs=label(mat,100+step)
            self.assertEqual(len(pairs['paired']),4)
            for typ in pairs:
                self.assertEqual(Counter(i//4 for i,j in pairs[typ]),Counter({0:2,1:2}))
            batch,merged,prior=history(z,pairs,mat,book,4,step)
            self.assertTrue(all(t<step for t,i in prior))
            self.assertEqual(len(merged['paired']),len(merged['random']))
            for one,two in zip(merged['paired'],merged['random']):
                self.assertEqual(len(set(batch[k]['role'] for k in one+two)),1)
        for q in mat.values():q['all']['sig']='one'
        self.assertEqual(label(mat,1)[0]['paired'],[])

    def test_validation_does_not_pick_violators(self):
        def sample(x,r,i):return dict(cost=x,limits=[r],scene='a',behavior=str(i))
        g={'test':[[['p','q']]]}
        evidence={idof('base'):[sample(100,0,i) for i in range(20)],
                  idof(['p','q']):[sample(80,1.1 if i<2 else 0,i) for i in range(20)]}
        self.assertEqual(choose(g,evidence)['selected']['test'],['base'])
        evidence[idof(['p','q'])][1]['limits']=[0]
        self.assertEqual(choose(g,evidence)['selected']['test'],[['p','q']])
