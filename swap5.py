"""Mechanism check using fresh trajectories; run only after both catalogs have been generated."""
from pathlib import Path
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from statistics import mean
from collections import Counter
from src.study5 import archived,read_data,write_data,catalog,rounds,DOMAINS,SCENARIOS,STRESS,calc,bad,record
from src.experiment import load,idof,canon
from src.analysis4 import report_csv
from src.train5 import N
from train5 import REPS,STEPS
def summary(out,task):
    count=Counter();trace=[]
    for r in range(REPS):
        m=0
        for z in rounds(out,task,r):
            assert len(z['rows'])==2*N
            assert len(z['cells'])==(1+N)**2
            a,b=z['labels']['paired'],z['labels']['random']
            assert [x//N for x,y in a]==[x//N for x,y in b]
            assert all(x//N==y//N for x,y in a+b)
            n=len(a);q=len(z['rehearsal']);m+=n
            count.update(rounds=1,distinct_roles=len(set(x//N for x,y in a)),new=n,replayed=q,
                code=len(z['rows']),cells=len(z['cells']),updated=int(n+q>0),
                inherited=int(n+q>0 and z['step']<STEPS),empty=int(n==0),only_replay=int(n==0 and q>0),
                shared=len(set(map(tuple,a)).intersection(map(tuple,b))),switched=int(z['parent']!=z['feedback']['leader']))
            for c in z['comparisons']:
                count['strict']+=int(c['robust']=='stable')
                count['pooled']+=int(c['pooled']=='stable')
            trace.append(dict(rep=r,step=z['step'],new=n,replay=q,dev=z['feedback']['saved'],
                  elapsed_gradient_steps=len(z['training']['paired']['loss']),incoming=z['before']['paired'],
                  outgoing=z['after']['paired']))
    return dict(counts=dict(count),trace=trace)

def sample(args):
    task,code=args
    return [calc(task,code,sc,s) for sc in SCENARIOS[task]+STRESS[task] for s in range(5000,5008)]
def combine(out,task,pool,verify):
    g=catalog(out,None,task,True)
    tdir=out/task/'module'
    record(tdir/'inventory.json',summary(out,task),verify)
    design=[]
    registry={idof('base'):'base'}
    for arm in ('paired','transfer'):
        for r in range(REPS):
            source=task if arm=='paired' else DOMAINS[1-DOMAINS.index(task)]
            seen=set()
            for z in rounds(out,source,r):
                for x in z['cells']:
                    a,b=x['i'],x['j']
                    seen.add((z['rows'][a-1]['code'] if a else z['parent'][0],z['rows'][N+b-1]['code'] if b else z['parent'][1]))
            for j,(f,t) in enumerate(zip(g['frozen'][r],g[arm][r])):
                codes=[f,[t[0],f[1]],[f[0],t[1]],t]
                ids=[idof(c) for c in codes]
                for code,h in zip(codes,ids):
                    if h in registry:assert registry[h]==code
                    registry[h]=code
                design.append((arm,r,j,tuple(t) not in seen and tuple(f) not in seen,ids))
    record(tdir/'programs.json',registry,verify)
    res={}
    keys=sorted(registry)
    for start in range(0,len(keys),128):
        chunk=keys[start:start+128]
        path=tdir/f'rows_{start:04d}.json.gz'
        if pool:
            raw=dict(zip(chunk,pool.map(sample,[(task,registry[k]) for k in chunk])))
            if verify or path.exists():assert archived(raw)==read_data(path)
            else:write_data(path,raw)
        else:raw=read_data(path)
        assert sorted(raw)==chunk
        res.update(raw)
        print(task,len(res),len(keys),flush=True)
    scenes=SCENARIOS[task]+STRESS[task]
    assert all([(x['scene'],x['seed']) for x in batch]==[(s,i) for s in scenes for i in range(5000,5008)] for batch in res.values())
    rows=[]
    for group in ['main']+list(STRESS[task]):
        def select(batch):
            return [x for x in batch if (x['scene'] in SCENARIOS[task] if group=='main' else x['scene']==group)]
        base=mean(x['cost'] for x in select(res[idof('base')]))
        for arm,r,j,novel,ids in design:
            batches=[select(res[h]) for h in ids]
            a,b,c,d=[mean(x['cost'] for x in batch) for batch in batches]
            rank=50*(a-b+c-d)/base
            margin=50*(a-c+b-d)/base
            total=100*(a-d)/base
            assert abs(rank+margin-total)<1.e-8
            rows.append(dict(scene=group,arm=arm,rep=r,draw=j,novel=novel,frozen=ids[0],replace_rank=ids[1],
                     replace_margin=ids[2],adapted=ids[3],rank=rank,margin=margin,delta=total,
                     before=100*(1-a/base),after=100*(1-d/base),bad_before=sum(map(bad,batches[0])),
                     bad_after=sum(map(bad,batches[3]))))
    report_csv(tdir/'paired.csv',rows,verify)
    s={}
    for arm in ['paired','transfer']:
        for group in ['main']+list(STRESS[task])+['novel']:
            y=[x for x in rows if x['arm']==arm and (x['scene']==group or group=='novel' and x['scene']=='main' and x['novel'])]
            s[arm+'_'+group]=dict(n=len(y),**{k:mean(x[k] for x in y) for k in ('rank','margin','delta','before','after')},
                                 **{k:sum(x[k] for x in y) for k in ('bad_before','bad_after')})
            print(task,arm,group,len(y),round(s[arm+'_'+group]['delta'],3))
    record(tdir/'summary.json',s,verify)
    print('PASS',task,'module and stress checks',len(registry)*48,flush=True)
if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('mode',choices=['run','quick','replay'])
    p.add_argument('--workers',type=int,default=9)
    p.add_argument('--out',type=Path,default=Path('study5'))
    a=p.parse_args()
    if a.mode=='run' and (a.out/'release.json').exists():raise ValueError('select fresh output')
    with ProcessPoolExecutor(a.workers) as pool:
        for task in DOMAINS:combine(a.out,task,None if a.mode=='quick' else pool,a.mode!='run')
