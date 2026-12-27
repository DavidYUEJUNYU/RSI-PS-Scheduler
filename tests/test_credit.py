import unittest
from pathlib import Path
from src.credit import (ROOT, ARMS, REPS, SPLITS, interventions, preference, quality, attempt,
                        Estimator, INIT, REFERENCE, verify_update, checked_adapter, load)
from src.congestion import TRAIN, CONFIRM, windows, simulate, BASE, blocks
import numpy as np

def grid(values):
    return {(i,j):dict(ok=True,dv=0.,dt=0.,e=float(v)) for i,row in enumerate(values)
            for j,v in enumerate(row)}

class CreditTests(unittest.TestCase):
    def test_rank_reversal_rejects(self):
        m=grid([[20,20],[10,14],[12,8]])
        swap=interventions(m)
        self.assertEqual(swap[0]['reason'],'reversal')
        self.assertFalse(preference('cross',m,swap))
        self.assertTrue(preference('whole',m,swap))

    def test_sufficient_support(self):
        for reason,a in [('thin',[1,2]),('tie',[2,2]),('stable',[1,1])]:
            m=grid([[1,1],a,[2,2]])
            s=interventions(m)
            self.assertEqual(s[0]['reason'],reason)
            self.assertEqual(bool(preference('cross',m,s)),reason=='stable')
            self.assertFalse(preference('fixed',m,s))

    def test_budget_beats_energy(self):
        self.assertLess(quality(dict(e=10,ok=True)),quality(dict(e=1,ok=False,dv=0.,dt=51.)))

    def test_bad_code(self):
        m=Estimator(REFERENCE)
        for line in ['[peak, fast]','missing * fast','(1).__class__','fast + eval("1")']:
            self.assertIn('error',attempt(m,INIT,line,'guard'))
        self.assertIn('error',attempt(m,INIT,'idle - idle','basis'))

    def test_record_integrity(self):
        for d in (ROOT/'credit',ROOT/'credit_syntax'):
            for r in range(REPS):
                first=[load(d/'rounds'/f'{a}_{r}_1.json') for a in ARMS]
                for x in first[1:]:
                    for k in ('batch','before','query','diagnosis'):self.assertEqual(x[k],first[0][k])
                for arm in ARMS:
                    h=first[0]['before']
                    for step in range(1,6):
                        x=load(d/'rounds'/f'{arm}_{r}_{step}.json')
                        self.assertEqual(x['before'],h)
                        checked_adapter(d,h)
                        verify_update(x['preference'],h,x['after'],x['training'])
                        self.assertLessEqual(len(x['matrix']),16)
                        if arm=='fixed':self.assertEqual(h,x['after'])
                        h=x['after']
                    checked_adapter(d,h)

    def test_missing_step(self):
        with self.assertRaises(ValueError):verify_update([{}],'a','a',{})
        with self.assertRaises(ValueError):verify_update([],'a','b',{})

    def test_heldout_separation(self):
        seen=set()
        for ids in [SPLITS[k] for k in ('build','select','hold')]+[TRAIN,CONFIRM,range(1200,1260)]:
            self.assertFalse(seen.intersection(ids))
            seen.update(ids)

    def test_half_open_window(self):
        self.assertEqual(windows([0.,1950.,2000.],[True,False,True]).tolist(),[False]*3)
        self.assertEqual(windows([0.,1950.,2000.],[True,True,False]).tolist(),[True,False,False])

    def test_instrument_does_not_change_delays(self):
        d={}
        a=simulate(BASE,'high',901,arrival_delay=d)
        self.assertEqual(a,simulate(BASE,'high',901))
        self.assertEqual(len(d),a['n'])
        self.assertAlmostEqual(float(np.percentile(list(d.values()),95)),a['tt'])

    def test_alarm_fallback(self):
        fn=blocks(dict(library=[],w=[1]+[0]*7))
        a=simulate(BASE,'burst',901,router=fn)
        self.assertEqual(a,simulate(BASE,'burst',901))
        self.assertEqual(fn.count,a['n'])

    def test_warmup(self):
        fn=blocks(dict(library=[],w=[-1]+[0]*7,ceiling=0.))
        a=simulate(BASE,'high',902,seconds=5,router=fn)
        self.assertEqual(a,simulate(BASE,'high',902,seconds=5))
        self.assertEqual(fn.count,a['n'])

    def test_final_pairing(self):
        stats=load(ROOT/'recovery'/'calibrated'/'summary.json')
        for x in stats.values():
            self.assertEqual(len(x['seeds']),60)
            self.assertEqual(x['ok'],sum(v['ok'] for v in x['runs']))
            self.assertAlmostEqual(x['e'],sum(x['seeds'])/60,places=6)

    def test_evidence_counts(self):
        for mode in ('credit','credit_syntax'):
            a=load(ROOT/mode/'audit.json')
            self.assertEqual(len(a['steps']),45)
            self.assertEqual(len(a['probes']),9)
            self.assertEqual(len(load(ROOT/mode/'numeric.json')),45)
            for v in a['probes']:
                if v['arm']=='fixed':self.assertEqual(v['on'],v['off'])

    def test_diagnosis_rotation(self):
        for mode in ('free','syntax'):
            files=sorted((ROOT/'diagnosis'/mode).glob('*.json'))
            self.assertEqual(len(files),45)
            for f in files:
                arm,rep,step=f.stem.split('_')
                x=load(f)
                self.assertEqual(x['donor'],f'{arm}_{(int(rep)+1)%3}_{step}.json')
                d=ROOT/('credit' if mode=='free' else 'credit_syntax')/'rounds'
                source=load(d/f.name)
                self.assertEqual(x['model'],source['before'])
                self.assertEqual(x['seed'],source['seed']+1)

    def test_matched_counterfactuals(self):
        rows=load(ROOT/'diagnosis'/'results.json')['details']
        self.assertEqual(sum(r['condition']=='swap' for r in rows),90)
        self.assertEqual(len(set((x['record'],x['condition'],x['mode']) for x in rows)),len(rows))
        for r in rows:
            self.assertEqual(r['original_metrics']['version'],r['original'])
            self.assertEqual(r['control_metrics']['version'],r['control'])
            self.assertLessEqual(len(r['control_grid']),16)
            self.assertEqual(r['winner_diff'],r['original']!=r['control'])
