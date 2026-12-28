"""Exact one-draw costs conditional on identical monotone programs. No target selection."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from argparse import ArgumentParser
from itertools import product
import numpy as np
from src.study5 import TASKS,DOMAINS,origin,flip,holm,collect,data,bad,SCENARIOS
from src.policy5 import Writer5,prompts,ROLE,VOCAB,expression
from src.direction5 import clean_forms
from src.analysis4 import record,estimate
from src.credit import checked_adapter
from src.experiment import load,idof

SEEDS={'gpu':range(5800,5832),'cache':range(5900,5932)}
TARGET={'gpu':'transfer','cache':'direction'}
ARMS=['prior','frozen','paired','random','transfer','transfer_random','ordinary','direction']

def point(out,task,arm,r):
    if arm=='prior':return None,None
    if arm in ('direction','ordinary'):
        h=load(out/'direction'/'endpoints.json')[r][arm]
        assert h==load(out/'direction'/'source'/'rounds'/f'{r:02d}_08.json')['after'][arm]
        return 'direction/source',h
    return origin(out,task,r,arm)

def normalize(logp):
    q=np.exp(np.array(logp,dtype=float))
    assert q.shape==(2,20) and (q>0.).all() and (q.sum(1)<1.000001).all()
    return q/q.sum(1,keepdims=True)

def likelihood(net,qs,forms):
    ps=[net.prompt_ids(q,k+' =') for q,k in zip(qs,ROLE)]
    rows=[]
    for j,x in product(range(2),forms):
        ids=[VOCAB.index(c) for c in x.split()]
        assert expression(ids)==x
        rows.append(dict(role=j,ids=ids))
    with net.t.no_grad():
        values=[]
        for i in range(0,len(rows),10):
            values+=net.scores(ps,rows[i:i+10]).cpu().tolist()
        return [values[:20],values[20:]]

def scores(out,task,net,mode):
    path=out/'conditional'/task/'probabilities.json'
    old=load(path) if path.exists() else None
    forms=clean_forms()
    qs=prompts(task)
    seen={}
    table={}
    for arm in ARMS:
        table[arm]=[]
        for r in range(16):
            src,h=point(out,task,arm,r)
            if h:
                w=checked_adapter(out/src,h)
                k='frozen' if arm=='frozen' else h
                if arm=='frozen':
                    assert not any(v.any() for name,v in w.items() if name.endswith('_B'))
                if k not in seen:
                    if net:
                        net.restore(w)
                        logp=likelihood(net,qs,forms)
                        if arm=='frozen':
                            net.enable=False
                            np.testing.assert_allclose(likelihood(net,qs,forms),logp,rtol=.0002,atol=.00002)
                            net.enable=True
                        if old:
                            expected=old['table'][arm][r]['logp']
                            np.testing.assert_allclose(logp,expected,rtol=.0002,atol=.00002)
                            logp=expected
                    else:logp=old['table'][arm][r]['logp']
                    seen[k]=logp
                lp=seen[k]
                dist=normalize(lp)
            else:
                lp=None
                dist=np.full((2,20),.05)
            table[arm].append(dict(src=src,h=h,logp=lp,distribution=dist.tolist()))
        print('score',task,arm,len(seen),flush=True)
    record(path,dict(forms=forms,task=task,prompts=qs,table=table),mode!='score')
    return table

def collect_group(job):
    prev=TASKS['direct']
    TASKS['direct']=SEEDS[job[0]]
    try:return collect(job)
    finally:TASKS['direct']=prev
class Worker:
    def __init__(self,pool):self.pool=pool
    def map(self,fn,items):
        assert fn is collect
        return self.pool.map(collect_group,items)

def run(out,task,tab,pool,verify):
    root=out/'conditional'
    f=clean_forms()
    pairs=[list(p) for p in product(f,repeat=2)]
    prev=TASKS['direct']
    TASKS['direct']=SEEDS[task]
    try:
        rows=data(root,'direct',task,['base']+pairs,Worker(pool) if pool else None,verify)
    finally:TASKS['direct']=prev
    def arrays(p,key):
        a=np.array([key(r) for r in rows[idof(p)]],dtype=float)
        return a.reshape((len(SCENARIOS[task]),len(SEEDS[task])))
    costs=np.array([arrays(p,lambda x:x['cost']) for p in pairs])
    risks=np.array([arrays(p,bad) for p in pairs])
    ref=arrays('base',lambda x:x['cost']).mean()
    summ={}
    for arm,reps in tab.items():
        c=[];b=[]
        for example in reps:
            x,y=example['distribution']
            q=np.outer(x,y).reshape(-1,1,1)
            assert abs(q.sum()-1)<1.e-10
            c.append((costs*q).sum(0))
            b.append((risks*q).sum(0))
        c=np.array(c)
        summ[arm]=dict(cost=float(c.mean()),saved=float(100*(1-c.mean()/ref)),
            by_rep=c.mean((1,2)).tolist(),by_seed=c.mean((0,1)).tolist(),
            violation_percent=float(100*np.mean(b)),max_scene_bad=float(100*np.max(np.mean(b,axis=(0,2)))))
    for arm,x in summ.items():
        x['compare']={}
        for k in ('frozen','prior','ordinary','random','transfer_random'):
            if k==arm:continue
            a=summ[k]
            delta=np.subtract(a['by_rep'],x['by_rep'])
            x['compare'][k]=dict(rep=estimate(a['by_rep'],x['by_rep']),seed=estimate(a['by_seed'],x['by_seed']),
                    p=flip(delta),wins=int(np.sum(delta>1e-10)),losses=int(np.sum(delta< -1e-10)))
        print(task,arm,x['saved'],x['violation_percent'],flush=True)
    record(root/task/'summary.json',summ,verify)
    return summ[TARGET[task]]['compare']

if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('mode',choices=['score','audit','test','quick','replay'])
    p.add_argument('--model',default='models/qwen')
    p.add_argument('--out',type=Path,default=Path('study5'))
    p.add_argument('--workers',type=int,default=8)
    a=p.parse_args()
    if a.mode in ('score','test') and (a.out/'release.json').exists():raise ValueError('Choose fresh output.')
    net=Writer5(a.model) if a.mode in ('score','audit') else None
    tables={task:scores(a.out,task,net,a.mode) for task in DOMAINS}
    if net:print('PASS conditional model',a.mode)
    else:
        tests={}
        with ProcessPoolExecutor(a.workers) as pool:
            for t in DOMAINS:
                c=run(a.out,t,tables[t],None if a.mode=='quick' else pool,a.mode!='test')
                for k in ['prior','frozen']:tests[t+'_'+k]=c[k]['p']
        stats=dict(target=TARGET,raw=tests,corrected=holm(tests))
        record(a.out/'conditional'/'adjusted.json',stats,a.mode!='test')
        print('PASS conditional',a.mode,stats)
