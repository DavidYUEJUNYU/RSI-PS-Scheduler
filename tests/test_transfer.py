import unittest
from collections import OrderedDict
from src.attribution import key,compare,summarize,contrasts,preferences,select
from src.domains import stream,START,parse,evaluate,SCENARIOS
from src.transfer import compare_records,Grid

def cell(a,b,sig,risk=0.):
    return {k:dict(sig=sig,cost=v,risk=risk,scene='x',metric=0)
            for k,v in zip(('all','A','B'),((a+b)/2,a,b))}
def pair(same=False,split=False):
    m={(1,0):cell(1,1,'a'),(2,0):cell(5,5,'b'),
       (1,1):cell(1,1,'a' if same else 'c'),
       (2,1):cell(6 if split else 5,0 if split else 5,'b' if same else 'd')}
    return m

class Attribution(unittest.TestCase):
    def test_equal_replays_cannot_multiply_evidence(self):
        m=pair(same=True)
        c=contrasts(m)
        self.assertEqual(preferences(m,c,'pooled'),[(0,1,2)])
        self.assertEqual(preferences(m,c,'distinct'),[])
        self.assertEqual(preferences(m,c,'paired'),[])
    def test_pooled_masks_reversal(self):
        m=pair(split=True)
        c=contrasts(m)
        self.assertEqual(preferences(m,c,'pooled'),[(0,1,2)])
        self.assertEqual(preferences(m,c,'distinct'),[(0,1,2)])
        self.assertEqual(preferences(m,c,'paired'),[])
    def test_stable_swap(self):
        m=pair()
        a=preferences(m,contrasts(m),'paired')
        self.assertEqual(a,[(0,1,2)])
        rev={(j,i):x for (i,j),x in m.items()}
        self.assertEqual(preferences(rev,contrasts(rev),'paired'),[(1,1,2)])
    def test_a_tie_is_not_a_second_strict_vote(self):
        m=pair();m[2,1]=cell(1,5,'e')
        self.assertEqual(preferences(m,contrasts(m),'paired'),[])
    def test_no_labels_for_frozen_model(self):
        m=pair()
        self.assertFalse(preferences(m,contrasts(m),'fixed'))
    def test_prefer_feasibility(self):
        m=pair();m[1,0]=cell(.001,.001,'x',1.002)
        self.assertEqual(select(m)[0],(1,1))
        self.assertTrue(key(m[1,0]['all'])>key(m[2,0]['all']))
    def test_majority_cannot_override_reversal(self):
        m=pair()
        m[1,2]=cell(10,10,'A');m[2,2]=cell(1,1,'B')
        self.assertFalse(preferences(m,contrasts(m),'paired'))
    def test_no_cross_scene_compensation(self):
        r=lambda s,x,loss:dict(behavior='x',scene=s,limits=x,cost=loss)
        y=summarize([r('A',[-5,-1],1),r('A',[-3,-2],3),r('B',[1,1.1],8)])
        self.assertEqual((y['cost'],y['risk'],y['scene'],y['metric']),(5,1.1,'B',1))
    def test_bad_snapshot_rejected(self):
        with self.assertRaises(AssertionError):compare_records(dict(x=1),dict(x=3),'a')
    def test_local_parser(self):
        self.assertEqual(parse('cache','basis','age * cost')((2.,0.,3.)),6.)
        for term in ('price','(lambda: 1)()','fast.__class__'):
            with self.assertRaises(ValueError):parse('gpu','guard',term)
    def test_independent_lru(self):
        for sc in SCENARIOS['cache']+('drift','longscan'):
            trace,cost=stream(sc,2222)
            resident=OrderedDict()
            penalty=miss=0
            for i in trace:
                if i in resident:resident.move_to_end(i)
                else:
                    penalty+=cost[i];miss+=1
                    if len(resident)==12:resident.popitem(last=False)
                    resident[i]=True
            d=evaluate('cache',START['cache'],sc,2222)
            self.assertEqual((d['cost'],d['raw'][0]),(penalty/len(trace),miss/len(trace)))
            self.assertEqual(d['limits'],[0.])
    def test_gpu_bypass(self):
        for sc in ('low','burst'):
            d=evaluate('gpu',('life','1 + peak'),sc,2199)
            a=evaluate('gpu','base',sc,2199)
            self.assertEqual(d,a)
    def test_interpreter_never_reads_future(self):
        for term in ('next_price','request[i+1]','future','total_hits'):
            with self.assertRaises(ValueError):parse('cache','guard',term)
