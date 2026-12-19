import unittest
from src.sim import *
from src.agent import MENU,parse
from src.experiment import evaluate,tournament,feasible,calibrate

class TestSystem(unittest.TestCase):
    def test_splits(self):
        self.assertEqual(len(set().union(*SEEDS.values())),16)
        for a,b in zip(arrivals('mid',101),arrivals('shift',101)):self.assertEqual(a[:2],b[:2])
    def test_timing(self):
        self.assertAlmostEqual(prefill(256),30.905196)
        self.assertAlmostEqual(limits()[0],46.789301)
        self.assertEqual(power(0,0),29.35)
        self.assertAlmostEqual(power(4,4*1024),326.39)
        self.assertAlmostEqual(power(4,4*256),290.39)
        self.assertEqual(len(calibrate()),18)
    def test_integral(self):
        g=Device();g.queue.append((0,256,0,0));g.load=1
        log=([],[],[0],[])
        g.advance(math.inf,log)
        self.assertAlmostEqual(g.extra,(power(1,256)-IDLE)*g.now/1000)
        self.assertAlmostEqual(g.now,prefill(256)+sum(decode(1,256+i) for i in range(1,128)))
        self.assertEqual(len(log[1]),127)
    def test_repeat(self):
        a=simulate(BASE,'low',1)
        self.assertEqual(a,simulate(BASE,'low',1));self.assertEqual(a['n'],sum(a['groups']))
        self.assertEqual(a['completed'],len(arrivals('low',1)))
    def test_reject(self):
        self.assertFalse(legal({**BASE,'risk':False}))
        with self.assertRaises(ValueError):simulate({**BASE,'exec':'cmd'},'low',1)
        old=dict(e=20)
        for ok,e in [(False,10),(True,30)]:
            entries=[dict(dev=dict(ok=ok,e=e),policy=FIXED)]
            self.assertEqual(tournament(BASE,old,entries)[0],BASE)
        self.assertEqual(tournament(BASE,old,[dict(dev=dict(ok=True,e=1),policy=FIXED)])[0],FIXED)
        self.assertFalse(feasible(dict(dt=5,dv=.51,complete=True)))
        self.assertFalse(feasible(dict(dt=51,dv=.1,complete=True)))
        self.assertFalse(feasible(dict(dt=5,dv=.1,complete=False)))
    def test_menu(self):
        a=parse([[[0.]*len(v) for v in MENU.values()]]*2,42,'random')
        self.assertTrue(all(map(legal,a)))
