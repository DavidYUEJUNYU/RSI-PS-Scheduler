"""Unit and intervention checks for both stages of v2."""
from pathlib import Path
from unittest import TestCase
from collections import Counter
import tempfile
from src.experiment import load,dump
from src.sim import ROOT, THR, BASE, Device, route, simulate
from src.forks import clone, branch, collect, SPLIT
from src.programs import Estimator,Judge,compile_line,clean,readrows,make_router
from src.revision import INIT,ARMS,trajectory
from src.guard import SPLITS

D=ROOT/'evolution'

class VersionTwo(TestCase):
    def test_split(self):
        seq=list(SPLIT.values())+list(SPLITS.values())+[range(100,110)]
        all_ids=[s for v in seq for s in v]
        self.assertEqual(len(all_ids),len(set(all_ids)))

    def test_restricted_numeric(self):
        for s in ['x[0]','gain.__class__','__import__("math")','gain ** 50',
                  'gain * nan','max(1)','gain ** gain','gain + [0]','a := 3','42']:
            with self.assertRaises(ValueError):compile_line(s,'score')
        a=compile_line('gain / wait if gain > 0 else 0','score')
        self.assertEqual(a((0,)*8+(5,0,0)),0)
        self.assertEqual(a((1,)*8+(5,0,0)),5)
        with self.assertRaises(ValueError):compile_line('gain + fill','basis')
        with self.assertRaises(ValueError):compile_line('life + 2','guard')

    def test_snapshot(self):
        a,b=Device(),Device()
        b.queue.append((0.,256,0,0));b.load=1
        b.advance(200.,([],[],[0,None,None,[]],[]))
        before=(b.load,b.now,b.tick,b.counts[:],list(b.running),b.kv,b.extra)
        call=(200.,512,1,1)
        x=branch(a,b,call)
        other=branch(b,a,call)
        after=(b.load,b.now,b.tick,b.counts[:],list(b.running),b.kv,b.extra)
        self.assertEqual(before,after)
        self.assertAlmostEqual(x[0],-other[0],8)
        self.assertAlmostEqual(x[1],-other[1],8)
        self.assertEqual(x[2],[-v for v in other[2]])
        self.assertGreater(x[2][0],0)
        self.assertEqual(branch(a,a,call),(0.,0.,[0]*4))

    def test_callback_identity(self):
        def ref(cards,t,L,g,i,thr):return route(cards,L,BASE,i,thr)
        self.assertEqual(simulate(BASE,'low',0),simulate(BASE,'low',0,router=ref))

    def test_repair_fallback(self):
        m=Estimator(D)
        p=dict(INIT,guard='pressure + 1')
        self.assertEqual(Judge(m).run(p,'burst',60),simulate(BASE,'burst',60))

    def test_paired_start_and_budget(self):
        rs=[load(x) for x in (D/'rounds').glob('*.json')]
        self.assertEqual(Counter(x['arm'] for x in rs),{k:15 for k in ARMS})
        for i in range(3):
            start=[x for x in rs if x['rep']==i and x['step']==1]
            self.assertEqual(len(set(x['id'] for x in start)),1)
            self.assertTrue(all(x['responses']==start[0]['responses'] for x in start))
        for x in rs:
            self.assertEqual(len(x['responses']),2)
            self.assertLessEqual(x['probe_after']['loss'],x['probe_before']['loss'])
            if x['arm']=='independent':self.assertFalse(x['features_before'])

    def test_tamper_detected(self):
        # Use an isolated copy. Replay must fail when a past diagnostic is changed.
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            r=load(D/'rounds'/'feedback_0_1.json')
            r['query']+=' injected'
            dump(p/'rounds'/'feedback_0_1.json',r)
            with self.assertRaisesRegex(ValueError,'Unexpected parent'):
                trajectory(Judge(Estimator(D)),p,'feedback',0,replay=True)

    def test_selected_features(self):
        m=Estimator(D)
        for snap in load(D/'frozen.json'):
            if 'predictor' in snap:
                self.assertLessEqual(m.check(tuple(snap['predictor']))['loss'],m.check(())['loss'])
        last=[load(D/'rounds'/('feedback_0_'+str(i)+'.json')) for i in range(1,6)]
        for a,b in zip(last,last[1:]):
            self.assertEqual(a['features_after'],b['features_before'])
            self.assertEqual(a['leader'],b['score_before'])
        self.assertTrue(any(a['score_before']!=a['leader'] for a in last))

    def test_test_never_selects(self):
        scores=readrows(D/'results'/'test.csv')
        self.assertEqual(len(scores),1620)
        self.assertTrue(all(x['completed']==x['n'] for x in scores))
        self.assertEqual(set(int(x['seed']) for x in scores),set(SPLITS['test']))
        self.assertEqual(len(readrows(D/'results'/'programs.csv')),90)

    def test_guard_progression(self):
        folder=D/'repair'
        final=load(folder/'frozen.json')
        for r in range(3):
            def seq(name):
                return [load(folder/'rounds'/f'{name}_{r}_{k}.json') for k in (1,2,3)]
            a,b=seq('repair'),seq('fresh')
            self.assertEqual(a[0]['responses'],b[0]['responses'])
            self.assertEqual(len({x['query'] for x in b}),1)
            for chain in (a,b):
                self.assertEqual(chain[-1]['after'],final[chain[0]['arm']][r])
                for left,right in zip(chain,chain[1:]):
                    self.assertEqual(left['after'],right['before'])
                    self.assertEqual(left['metrics_after'],right['metrics_before'])

    def test_second_stage(self):
        rows=readrows(D/'repair'/'test.csv')
        self.assertEqual(len(rows),2500)
        self.assertEqual(set(int(x['seed']) for x in rows),set(SPLITS['confirm']))
        self.assertTrue(all(x['completed']==x['n'] for x in rows))
        for name in ('feedback','fresh','repair','hand'):
            selected=[x for x in rows if x['arm']==name and x['load']=='burst']
            self.assertEqual(len(selected),60)
            observed=sum(float(x['dt'])>50 for x in selected)
            self.assertEqual(observed,load(D/'repair'/'summary.json')[name]['burst_fail'])

    def test_equal_action_despite_changed_expression(self):
        j=Judge(Estimator(D))
        g=load(D/'results'/'versions.json')
        for i in range(3):
            a,b=[],[]
            self.assertNotEqual(g['feedback'][i]['score'],g['no_score'][i]['score'])
            j.run(g['feedback'][i],'low',300,a)
            j.run(g['no_score'][i],'low',300,b)
            n=sum(left[4]!=right[4] for left,right in zip(a,b))
            self.assertEqual(n,[0,69,0][i])
