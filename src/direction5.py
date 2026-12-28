"""Preregistered follow-up. Reorder robust positive examples by a human structural prior.
The other learner sees the identical proposal bank and equal fresh/replay counts by role.
"""
from pathlib import Path
from functools import lru_cache
from itertools import product
from collections import Counter
from statistics import mean
import random
import numpy as np
from .train5 import N,START,grid,label,merit,feedback,verify_step
from .programs import compile_line
from .policy5 import FIELDS,expression,allowed,check_batch,prompts
from .analysis4 import record,estimate
from .verify5 import compare_generation
from .domains import baseline,SCENARIOS
from .credit import save_adapter,checked_adapter
from .learner import fingerprint
from .experiment import load,idof
from .study5 import data,TASKS,summarize_set,holm,DOMAINS,collect
from .attribution import contrasts
SOURCE='gpu'
SEEDS=((5200,5201),(5210,5211))
INIT=830000
ARMS=['direction','ordinary']
K=24
@lru_cache(None)
def violations(code):
    f=compile_line(code,'basis',FIELDS)
    n=[0]*4
    for x in product([0,1],repeat=4):
        for j,v in enumerate(x):
            if v:continue
            d=f(x[:j]+(1,)+x[j+1:])-f(x)
            n[j]+=int((j<2 and d<0) or (j>=2 and d>0))
    return tuple(n)
def grammar(sofar=()):
    if len(sofar)==5:
        yield expression(sofar)
    else:
        for a in allowed(sofar):yield from grammar(sofar+(a,))
def clean_forms():
    return [s for s in grammar() if not any(violations(s))]
def bank(mat,rows,notes,step):
    result={}
    for arm in ARMS:
        selected=[]
        more=[]
        for axis in (0,1):
            def cell(i,j):return mat[j,i] if axis else mat[i,j]
            records=[]
            seen=set()
            for x in sorted(contrasts(mat),key=lambda z:-z['support']):
                if x['axis']!=axis or x['robust']!='stable':continue
                a,b=(x['a'],x['b']) if x['direction']==1 else (x['b'],x['a'])
                profile=tuple(cell(i,j)['all']['sig'] for i in (a,b) for j in range(N+1))
                if profile in seen:continue
                seen.add(profile)
                ia,ib=axis*N+a-1,axis*N+b-1
                runs=violations(rows[ia]['code'])
                score=(sum(runs) if arm=='direction' else 0,merit(mat,axis,a,N))
                records.append((score,ia,ib))
            for score,ia,ib in sorted(records,key=lambda x:x[0])[:2]:
                selected.append([ia,ib])
                more.append((score,step,ia,ib,rows))
        result[arm]=dict(new=selected,replay=[],examples=list(rows),pairs=list(selected),more=more)
    for axis in (0,1):
        opts={}
        for arm in ARMS:
            opts[arm]=[]
            used=set()
            for score,t,ia,ib,old in sorted(notes[arm],key=lambda x:x[0]):
                if ia//N!=axis or old[ia]['code'] in used:continue
                used.add(old[ia]['code'])
                opts[arm].append((t,ia,ib,old))
        take=min(2,*(len(v) for v in opts.values()))
        for arm,x in result.items():
            for t,ia,ib,old in opts[arm][:take]:
                x['replay'].append([t,ia,ib])
                j=len(x['examples'])
                x['pairs'].append([j,j+1])
                x['examples']+=[old[ia],old[ib]]
    for arm,x in result.items():notes[arm]+=x.pop('more')
    for name in ('new','pairs'):
        assert [result['ordinary']['examples'][k]['role'] for k,_ in result['ordinary'][name]]==[result['direction']['examples'][k]['role'] for k,_ in result['direction'][name]]
    assert result['ordinary']['new']==label(mat,0)[0]['paired']
    return result

def learn(out,net,pool,rep,mode):
    d=out/'source'
    parent=list(START)
    notes={k:[] for k in ARMS}
    ref=mean(baseline(SOURCE,sc,s)[0] for sc in SCENARIOS[SOURCE] for block in SEEDS for s in block)
    cache={}
    if net:
        net.reset(INIT+rep)
        h=fingerprint(net.snapshot())
        if mode=='train':save_adapter(d,net.snapshot())
        record(out/'model.json',net.info,mode!='train')
    else:
        h=load(d/'rounds'/f'{rep:02d}_01.json')['before']['direction']
        assert not any(v.any() for k,v in checked_adapter(d,h).items() if k.endswith('_B'))
    state={k:h for k in ARMS}
    for step in range(1,9):
        file=d/'rounds'/f'{rep:02d}_{step:02d}.json'
        repeat=mode!='train' or file.exists()
        if repeat:z=load(file)
        seed=INIT+1000+rep*20+step
        qs=prompts(SOURCE)
        if net and (mode=='audit' or not repeat):
            net.restore(checked_adapter(d,state['direction']))
            rows=net.generate(qs,N,seed,True)
            if mode=='audit':compare_generation(z['rows'],rows)
        if repeat:rows=z['rows']
        check_batch(rows,seed,N)
        cells=grid(SOURCE,rows,parent,pool,cache,SEEDS) if pool else z['cells']
        mat={(x['i'],x['j']):x for x in cells}
        batch=bank(mat,rows,notes,step)
        fb=feedback(mat,rows,parent,ref)
        after={};stat={};labels={}
        for name in ARMS:
            b=batch[name]
            labels[name]=dict(new=b['new'],replay=b['replay'])
            if net and (mode=='audit' or not repeat):
                net.restore(checked_adapter(d,state[name]))
                stat[name]=net.update(qs,b['examples'],b['pairs'])
                w=net.snapshot()
                if mode=='audit':
                    actual=fingerprint(w)
                    target=checked_adapter(d,z['after'][name])
                    start=checked_adapter(d,state[name])
                    def norm(x):
                        return np.concatenate([(x[k]-start[k]).ravel() for k in sorted(x)]).astype('float64')
                    u,v=norm(w),norm(target)
                    err=float(np.linalg.norm(u-v)/max(1e-12,np.linalg.norm(v)))
                    print('AUDIT',SOURCE,rep,step,name,len(b['pairs']),int(actual==z['after'][name]),err,flush=True)
                    assert err<=.08
                else:after[name]=save_adapter(d,w)
            if repeat:
                stat[name]=z['training'][name]
                after[name]=z['after'][name]
                checked_adapter(d,after[name])
            verify_step(b['pairs'],state[name],after[name],stat[name])
        record(file,dict(rep=rep,step=step,source=SOURCE,before=state,after=after,parent=parent,rows=rows,
                seed=seed,panels=SEEDS,prompts=qs,cells=cells,feedback=fb,labels=labels,training=stat),repeat)
        print(mode,rep,step,len(labels['direction']['new']),len(labels['direction']['replay']),fb['saved'],flush=True)
        parent=fb['leader'];state=after
    return state
def train(out,net,pool,mode):
    weights=[learn(out,net,pool,i,mode) for i in range(16)]
    record(out/'endpoints.json',weights,mode!='train')
    print('PASS source',mode,len(weights))
