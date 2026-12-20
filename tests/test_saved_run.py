"""Smoke checks for the recorded run. No evaluation data enter src.agent."""
import csv
import json
import unittest

from src.agent import ARMS, parse, prompt
from src.experiment import idof, load
from src.sim import BASE, ROOT, THR, CAP, NOUT, prefill, decode, simulate, legal


class SavedRunTest(unittest.TestCase):
    def test_feedback_and_reconstruction(self):
        for arm in ARMS:
            for rep in range(3):
                version = BASE
                for t in range(1, 6):
                    rec = load(ROOT / 'logs' / f'{arm}_{rep}_{t}.json')
                    self.assertEqual(rec['parent'], version)
                    self.assertEqual(rec['seed'], 200000 + 100*rep + t)
                    fb = rec['context']
                    independent = arm in ('random', 'blind')
                    self.assertEqual(fb['parent'], BASE if independent else version)
                    self.assertEqual(len(fb['last_rounds']), 0 if independent else min(2,t-1))
                    self.assertEqual(rec['query'], '' if arm=='random' else prompt(fb))
                    proposed = parse(rec['logits'], rec['seed'], arm)
                    self.assertEqual(proposed, [e['policy'] for e in rec['entries']])
                    self.assertTrue(all(legal(p) for p in proposed))
                    winners = [e['policy'] for e in rec['entries'] if e['decision']=='accept']
                    self.assertLessEqual(len(winners), 1)
                    version = winners[0] if winners else version
                    self.assertEqual(rec['after'], version)
                    self.assertEqual(rec['version'], idof(version))

    def test_held_out_ids(self):
        frozen = load(ROOT/'logs'/'freeze.json')
        choices = {}
        for record in frozen:
            valid = [x for x in record['validation'] if x['val']['ok']]
            best = min(valid, key=lambda item: item['val']['e'])
            self.assertEqual(record['chosen'], best['policy'])
            choices[record['arm'], record['trial']] = idof(record['chosen'])
        self.assertEqual(len(choices), 12)
        with (ROOT/'results'/'test.csv').open(newline='',encoding='utf8') as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 900)
        for row in rows:
            self.assertEqual(row['completed'],row['n'])
            arm = row['method']
            if arm=='uniform':
                arm='rsi'
            if arm in ARMS:
                self.assertEqual(row['version'],choices[arm,int(row['rep'])])

    def test_a_real_route_change(self):
        rec = load(ROOT/'logs'/'rsi_0_2.json')
        before, after = [], []
        a = simulate(rec['parent'],'low',0,audit=before)
        b = simulate(rec['after'],'low',0,audit=after)
        self.assertEqual([x[:4] for x in before],[x[:4] for x in after])
        self.assertEqual(sum(l[4]!=r[4] for l,r in zip(before,after)),82)
        self.assertLess(b['e'],a['e'])
        self.assertLess(b['busy'],a['busy'])
        self.assertLess(prefill(1024)+decode(CAP,CAP*(1024+NOUT)),THR[-1])

    def test_weighing_and_budgets(self):
        report = load(ROOT/'evidence'/'evidence.json')
        self.assertEqual(report['paper']['different_action_pairs'],12)
        self.assertEqual(len(report['paper']['trace_exceptions']),2)
        self.assertEqual(report['rsi']['validation_ids'],report['blind']['validation_ids'])
        self.assertEqual(report['paper']['requests_per_version'],18595)
        self.assertAlmostEqual(report['paper']['pooled_savings_pct'],2.351866,places=5)
        for arm in ARMS:
            self.assertEqual(sum(report[arm]['decisions'].values()),30)
