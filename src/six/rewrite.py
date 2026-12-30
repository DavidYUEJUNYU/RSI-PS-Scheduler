"""Behavior-preserving code regeneration. This never runs on the primary panels.
Protocol 10 is exploratory, after the primary confirmations. 'draw' is GPU-only;
'verify' checks conditioned probabilities, sample paths and outcomes on CPU.
"""
import os
if __name__=='__main__':
    for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
        os.environ[k]='1'
from pathlib import Path
import time
import numpy as np
from . import splits as cfg
from .bench import Panel,domain
from .evaluation import registers,policies,compare_payload,score_unique
from .experiment import check,is_complete,done
from .generate import configure
from .training import load_writer
from .semantic import audit_rows,ids,FREE
from .composition import rngids,Ledger,Bound,collect,construct_flat,DRAWS,restrict
from .io import arrays,read,write,dump,sha,telemetry
from .stats import contrast,fields,write_csv,mean_ci

MODES=('joint','independent','frozen_joint','flat_joint','direct','frozen')
def pack(rows):
    return [(u['code'],v['code']) for u,v in zip(rows[:DRAWS],rows[DRAWS:])]

def source(root,t,r):
    folder=cfg.folders(root,t,r)/'online'
    assert is_complete(folder)
    rec=read(folder/'history.json.gz')
    return tuple(rec['deploy']),sha(folder/'history.json.gz')

def audit(t,r,ledger,rows):
    _,seed=rngids(t,r)
    audit_rows(rows,seed,DRAWS)
    pairs=pack(rows)
    assert all(v['partner']==pairs[i][0] for i,v in enumerate(rows[DRAWS:]))
    return [ledger.misses(x) for x in pairs]

def assert_conditions(ledger,rows,independent):
    for j,v in enumerate(rows):
        partner=v['partner']
        prefix=ledger.rank if j<DRAWS else (ledger.independent if independent else ledger.gate(partner))
        assert v['feasible']==prefix.count
        q=ids(v['code'])
        assert prefix.accepts(q)
        for h,i in enumerate(FREE):
            ok=prefix.valid(q[:i])
            assert v['possible'][h]==ok.astype(int).tolist()
            ps=np.array(v['unconstrained'][h])
            assert np.all(ps>=0) and np.all(ps<=1) and abs(ps.sum()-1)<2.e-12
            np.testing.assert_allclose(v['p'][h],restrict(ps,ok),atol=2.e-12,rtol=2.e-12)

def check_bundle(t,r,l,d):
    assert d['seeds']==list(rngids(t,r)) and d['modes']==list(MODES)
    assert d['n']==len(l.win) and d['terms']==len(l.index)
    assert d['anchor']==list(l.base)
    for m in MODES:
        rec=d['arms'][m];rows=rec['rows']
        assert rec['miss']==audit(t,r,l,rows)
        if m in ('direct','frozen'):continue
        assert_conditions(l,rows,m=='independent')
        if m=='flat_joint':assert rows==construct_flat(l,DRAWS,rngids(t,r)[1])
        if m=='independent':
            assert rows[:DRAWS]==d['arms']['joint']['rows'][:DRAWS]
            for a,b in pack(rows):
                assert l.misses((a,l.base[1]))==0 and l.misses((l.base[0],b))==0
        else:assert sum(rec['miss'])==0

def draw(root,out,tasks,model,ref=None):
    check(out,'composition_'+('verify' if ref else 'draw')+'_'+'_'.join(tasks),None if ref else model)
    w=None if ref else load_writer(model)
    for t in tasks:
        for r in range(cfg.REPS):
            path=cfg.folders(out,t,r)/'proposal'
            if not ref and is_complete(path):continue
            start=time.perf_counter()
            anchor,stamp=source(root,t,r)
            probe=collect(t,r,anchor)
            led=Ledger(probe,anchor)
            if ref:
                old=cfg.folders(ref,t,r)/'proposal'
                assert is_complete(old)
                compare_payload(probe,arrays(old/'probes.npz'))
                d=read(old/'draw.json.gz')
                assert d['history']==stamp
                check_bundle(t,r,led,d)
            else:
                s,seed=rngids(t,r)
                arms={}
                trace=dict(task=t,repeat=r,modes=MODES,seeds=[s,seed],anchor=anchor,history=stamp,n=len(led.win),
                       terms=len(led.index),setup=time.perf_counter()-start,arms=arms)
                dump(path/'probes.npz',**probe)
                with telemetry(path/'power.json'):
                    for m in MODES:
                        tick=time.perf_counter()
                        if m=='flat_joint':
                            rows=construct_flat(led,DRAWS,seed)
                            info=None
                        else:
                            spec=(t,'base',None,'mask') if m.startswith('frozen') else (t,'online','online','both')
                            h,info=configure(w,root,r,spec)
                            if m not in ('direct','frozen'):h=Bound(led,h,m=='independent')
                            rows=w.generate(t,DRAWS,seed,h)
                        spent=time.perf_counter()-tick
                        miss=audit(t,r,led,rows)
                        if m.endswith('joint'):assert not any(miss)
                        arms[m]=dict(rows=rows,info=info,elapsed=spent,miss=miss)
                assert arms['independent']['rows'][:DRAWS]==arms['joint']['rows'][:DRAWS]
                write(path/'draw.json.gz',trace)
                done(path)
            print('PROPOSAL',t,r,'states',len(led.win),'seconds',round(time.perf_counter()-start,2),flush=True)

def fresh(t):
    start=46000+cfg.TASKS.index(t)*400
    return range(start,start+64)
def table(root,t,modes=MODES,seedfn=fresh):
    db,add=registers(t)
    index=[];stamps=[]
    for r in range(cfg.REPS):
        path=cfg.folders(root,t,r)/'proposal'
        assert is_complete(path)
        rec=read(path/'draw.json.gz')
        ids={m:[add(p) for p in pack(rec['arms'][m]['rows'])] for m in modes}
        ids.update(anchor=[add(rec['anchor'])],expert=[add(domain(t).EXPERT)],base=[0])
        stamps.append(sha(path/'draw.json.gz'))
        index.append(ids)
    return dict(db=db,index=index,stamps=stamps,seeds=list(seedfn(t)))

def test(out,tasks,workers,ref=None,modes=MODES,seedfn=fresh,tag='composition'):
    check(out,tag+('_check' if ref else '_test'))
    src=ref or out
    for t in tasks:
        path=out/t/'confirmation'
        if not ref and is_complete(path):continue
        book=table(src,t,modes,seedfn)
        if ref:
            from .replay import identical
            reference=ref/t/'confirmation'
            assert is_complete(reference)
            old=read(reference/'registry.json.gz')
            identical(book,old)
        db=policies(book['db'])
        write(path/'registry.json.gz',book)
        with Panel(t,seedfn(t),workers=workers,limit=0) as panel:
            for j in range(0,len(db),512):
                f=f'score{j:05}.npz'
                payload=score_unique(panel,db,list(range(j,min(j+512,len(db)))),False)
                if ref:compare_payload(payload,arrays(reference/f))
                dump(path/f,**payload)
                print('TEST',t,min(j+512,len(db)),len(db),flush=True)
        done(path)

def report(out,t,modes=MODES,vs=None):
    path=out/t/'confirmation'
    assert is_complete(path)
    book=read(path/'registry.json.gz')
    score=[arrays(f) for f in sorted(path.glob('score*.npz'))]
    merge=lambda key:np.concatenate([x[key] for x in score])
    assert merge('ids').tolist()==list(range(len(book['db'])))
    s=merge('stats');v=merge('seed_cost');dig=merge('digest')
    res={};samples={};ctr={}
    assert len(book['stamps'])==cfg.REPS
    draws=[]
    for r in range(cfg.REPS):
        pre=cfg.folders(out,t,r)/'proposal'
        assert is_complete(pre) and sha(pre/'draw.json.gz')==book['stamps'][r]
        draws.append(read(pre/'draw.json.gz'))
    anchor=np.array([x['anchor'][0] for x in book['index']])[:,None]
    for k in book['index'][0]:
        ix=np.array([x[k] for x in book['index']])
        samples[k]=v[ix][...,0].mean(1)
        a=s[ix]
        stat=dict(saving=float(100*(1-a[:,:,0].mean())),pooled=float(100*(1-a[:,:,1].mean())),
                  relative=float(a[:,:,0].mean()),cost=float(samples[k].mean()),worst=float(a[:,:,4].max()),
                  mean_infeasible=int((a[:,:,2]>1+1.e-10).sum()),failure=float(a[:,:,3].mean()),
                  n=int(ix.size),distinct_codes=float(np.mean([len(set(z)) for z in ix])),
                  distinct_actions=float(np.mean([len(set(z)) for z in dig[ix]])),
                  seen_program=int((ix==anchor).sum()),same_actions=int((dig[ix]==dig[anchor]).sum()))
        if k in modes:
            missed=np.array([z['arms'][k]['miss'] for z in draws])
            nobs=np.array([z['n'] for z in draws])[:,None]
            stat.update(changed=int((missed>0).sum()),changed_frac=mean_ci((missed>0).mean(1)),
                        miss_rate=mean_ci((missed/nobs).mean(1)),miss=int(missed.sum()),
                        gen_s=float(sum(z['arms'][k]['elapsed'] for z in draws)))
            if 'feasible' in draws[0]['arms'][k]['rows'][0]:
                f=np.array([[q['feasible'] for q in z['arms'][k]['rows']] for z in draws])
                stat['median_available']=np.median(f.reshape(cfg.REPS,2,DRAWS),axis=(0,2)).tolist()
        res[k]=stat
    if vs is None:
        vs=[('joint',m) for m in samples if m!='joint']+[('direct','frozen'),('direct','base'),
                 ('independent','direct'),('independent','anchor'),('frozen_joint','frozen')]
    for a,b in vs:
        ctr[a+'_vs_'+b]=contrast(samples[a],samples[b],both=True)
    return dict(metrics=res,contrast=ctr,decisions=int(sum(z['n'] for z in draws)),training_replays=8*cfg.REPS,
                setup_s=float(sum(z['setup'] for z in draws)),seeds=book['seeds'])

def main():
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['draw','test','verify','report'])
    p.add_argument('--tasks',nargs='+',choices=cfg.TASKS,default=cfg.TASKS)
    p.add_argument('--workers',type=int,default=6)
    p.add_argument('--source',type=Path,default=cfg.ARCHIVE)
    p.add_argument('--out',type=Path,default=Path('replay/composition'))
    p.add_argument('--reference',type=Path,default=cfg.ROOT/'study6/composition')
    p.add_argument('--model',type=Path)
    a=p.parse_args()
    if not __debug__:raise RuntimeError('Assertions required')
    if a.phase=='draw' and not a.model:p.error('Pass the local Qwen directory')
    ref=a.reference if a.phase=='verify' else None
    if ref:assert a.out.resolve()!=ref.resolve()
    if a.phase in ('draw','verify'):draw(a.source,a.out,a.tasks,a.model,ref)
    if a.phase in ('test','verify'):test(a.out,a.tasks,a.workers,ref)
    if a.phase in ('report','verify'):
        data={t:report(ref or a.out,t) for t in a.tasks}
        write(a.out/'results.json',data)
        write_csv(a.out/'effects.csv',[dict(task=t,comparison=key,**fields(d)) for t,q in data.items() for key,d in q['contrast'].items()])
        if ref:
            from .replay import identical
            gold=read(ref/'results.json')
            identical(data,{k:gold[k] for k in data})
        print('Confirmed composition',list(data))
if __name__=='__main__':main()
