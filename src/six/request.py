"""Protocol 14. Paired individual and group outcomes for three fixed sets of code."""
import os
if __name__=='__main__':
    for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
        os.environ[k]='1'
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import argparse,hashlib
import numpy as np
from . import splits as cfg,gpu,accounting,latency
from .io import read,write,dump,arrays,sha
from .experiment import check,is_complete,done
from .evaluation import registers,policies,compare_payload
from .stats import contrast,write_csv,fields
from .replay import identical
from .lang import compile_pair

SEEDS=range(58000,58256)
COLUMNS=accounting.NAMES+('initial_late','no_option','risk_withheld','changed','tt_error')
ARMS=('online_12','frozen_12','expert')
VARIANTS=('primary','protected','quickest','joint')
RULES=dict(primary=None,protected=latency.locked(),quickest=np.r_[latency.locked(),50.,0.],
           joint=np.r_[latency.locked(),50.,1.])

def chart(root):
    groups=latency.pool(root)
    groups['expert']=[gpu.EXPERT]*cfg.REPS
    db,add=registers('gpu')
    index=dict(base=[0]*cfg.REPS,v5=[add(p,mode=1) for p in groups['v5']])
    for label,opt in RULES.items():
        for method in ARMS:
            index[label+'_'+method]=[add(p,mode=4 if opt is not None else 2,opt=opt) for p in groups[method]]
    return dict(fields=COLUMNS,db=db,index=index,seeds=list(SEEDS),scenes=list(gpu.SCENES),
                selection=sha(root/'gpu/validation/book.json.gz'))

def digest(a):
    h=hashlib.blake2b(np.asarray(a,dtype='<i4').tobytes(),digest_size=8)
    return int.from_bytes(h.digest(),'little')

def row(sc,seed,db):
    sample=gpu.input_gpu(sc,seed);ref=None;result=[];logs=[];actions=[]
    for p,m,key,z in db:
        special=len(z)==31
        opt=np.asarray(z) if z else None
        basecost,stats,route,checks,detail=gpu.policy_run(sc,seed,p,m,opt,key)
        acts,test=accounting.summary(sample,route)
        assert abs(test[0]-basecost)<1.e-7 and np.max(np.abs(test[1:]-stats))<1.e-7
        actions.append(digest(route))
        if ref is None:
            assert m==0
            ref=acts
        data=accounting.differences(acts,ref,test)
        result.append([*test,len(route),*detail[:8]])
        if special:
            deviation=np.max(np.abs(checks[:,0]*1e-6-acts[0]))
            assert deviation<5.1e-7
            assert np.array_equal(checks[:,2]+checks[:,3],acts[0]-ref[0]>50.+1.e-8)
            assert not (checks[:,2]*checks[:,3]).any()
            assert z[30] or not checks[:,3].any()
            assert np.array_equal(np.bincount(sample[2],weights=acts[1],minlength=4),checks[:,5:9].sum(0))
            assert np.all(checks[:,1]>=checks[:,2]+checks[:,3]) and np.all(checks[:,4]<=checks[:,1])
            data.extend([*checks[:,1:5].sum(0),deviation])
        else:data.extend([0]*5)
        logs.append(data)
    return result,logs,actions

def test(root,out,workers,ref=None):
    check(out,'arrival_'+('check' if ref else 'test'))
    folder=out/'test'
    if not ref and is_complete(folder):return
    book=chart(root);db=policies(book['db'])
    if ref:
        assert is_complete(ref/'test')
        identical(book,read(ref/'test/book.json.gz'))
    write(folder/'book.json.gz',book)
    for s in gpu.SCENES:
        m=len(SEEDS)
        y=np.empty((len(db),m,15))
        h=np.empty((len(db),m),np.uint64)
        g=np.empty((len(db),m,len(COLUMNS)))
        # Warm up a single worker before opening the pool.
        first=row(s,SEEDS[0],db)
        y[:,0,:],g[:,0,:],h[:,0]=first
        with ThreadPoolExecutor(workers) as pool:
            for j,data in enumerate(pool.map(lambda n:row(s,n,db),SEEDS[1:]),1):
                y[:,j,:],g[:,j,:],h[:,j]=data
        payload=dict(cost=y,features=g,actions=h)
        if ref:compare_payload(payload,arrays(ref/'test'/(s+'.npz')))
        dump(folder/(s+'.npz'),**payload)
        print('ARRIVAL',s,len(db),m,'time error (ms)',g[:,:,-1].max(),flush=True)
    done(folder)

def report(root,out):
    path=root/'test'
    assert is_complete(path)
    book=read(path/'book.json.gz');index=book['index'];seeds=book['seeds']
    assert seeds==list(SEEDS) and book['fields']==list(COLUMNS)
    data=[arrays(path/(k+'.npz')) for k in gpu.SCENES]
    raw=np.stack([d['cost'] for d in data],axis=1)
    logs=np.stack([d['features'] for d in data],axis=1)
    results={};late={};en={};shifts={};pit=[];rows=[]
    for tag,where in index.items():
        v=raw[where];d=logs[where]
        main=latency.summarize(v,raw[0])
        en[tag]=v[:,:4,:,0].mean(1)
        cuts={}
        protected=tag.startswith(('quickest_','joint_'))
        for i,sc in enumerate((*gpu.SCENES,'main')):
            scope=d[:,:4] if sc=='main' else d[:,i:i+1]
            cols={name:scope[...,j] for j,name in enumerate(COLUMNS)}
            if sc=='main':
                late[tag]=cols['tt_worse50'].sum((1,2))/cols['n'].sum((1,2))
                shifts[tag]=(cols['more_stalls']).sum((1,2))/cols['n'].sum((1,2))
            n=int(cols['n'].sum())
            obj=dict(n=n,unreplicated=n//cfg.REPS)
            for k in COLUMNS[8:16]:
                obj[k]=int(cols[k].sum())
                if 'stalls' in k and k.startswith(('new','avoided')):continue
                obj[k+'_rate']=float(obj[k]/n)
            if protected:
                for k in ['initial_late','no_option','risk_withheld','changed']:
                    obj[k]=int(cols[k].sum())
                assert obj['tt_worse50']==obj['no_option']+obj['risk_withheld']
                obj['tt_error']=float(cols['tt_error'].max())
            for feat in ('tt','stalls'):
                x=cols['max_'+feat+'_increase']
                r,g,j=np.unravel_index(x.argmax(),x.shape)
                obj['max_'+feat]=float(x[r,g,j])
                pit.append(dict(method=tag,group=sc,scene=gpu.SCENES[g if sc=='main' else i],
                    seed=seeds[j],repeat=int(r),request=int(cols['max_'+feat+'_index'][r,g,j]),
                    metric=feat,difference=float(x[r,g,j])))
            cuts[sc]=obj
            rows.append(dict(method=tag,scene=sc,**obj))
        results[tag]=dict(service=main,requests=cuts)
    comp={}
    pairs={a:[b+'_'+a for b in VARIANTS] for a in ARMS}
    for series in pairs.values():
        for name in series:
            for ref in series+['base','v5']:
                if name==ref:continue
                key=name+'_vs_'+ref
                comp[key]=dict(energy=contrast(en[name],en[ref],both=True),
                       reduction_late_pp=contrast(late[ref],late[name],inc=True),
                       reduction_more_stalls_pp=contrast(shifts[ref],shifts[name],inc=True))
    for a in VARIANTS:
        for b in ('expert','frozen_12'):
            name=a+'_online_12';ref=a+'_'+b
            comp[name+'_vs_'+ref]=dict(energy=contrast(en[name],en[ref],both=True),
                  reduction_late_pp=contrast(late[ref],late[name],inc=True),
                  reduction_more_stalls_pp=contrast(shifts[ref],shifts[name],inc=True))
    final=dict(metrics=results,comparisons=comp,cases=pit,programs=len(book['db']),seeds=seeds)
    write(out/'results.json',final)
    write_csv(out/'requests.csv',rows)
    write_csv(out/'cases.csv',pit)
    write_csv(out/'comparisons.csv',[dict(comparison=k,metric=m,**fields(val)) for k,values in comp.items() for m,val in values.items()])
    return final

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('test','report','verify'))
    p.add_argument('--source',type=Path,default=cfg.ARCHIVE)
    p.add_argument('--out',type=Path,default=Path('replay/request'))
    p.add_argument('--reference',type=Path,default=cfg.ROOT/'study6/request')
    p.add_argument('--workers',type=int,default=5)
    a=p.parse_args()
    assert __debug__
    ref=a.reference if a.phase=='verify' else None
    if ref:assert ref.resolve()!=a.out.resolve()
    if a.phase!='report':test(a.source,a.out,a.workers,ref)
    res=report(ref or a.out,a.out)
    if ref:identical(res,read(ref/'results.json'))
    for method,d in res['metrics'].items():
        s=d['service'];v=d['requests']['main']
        print(method,*(round(s[k],4) for k in ('saving','pooled')),s['counts'],
              'paired late',v['tt_worse50'],'rate',round(v['tt_worse50_rate']*100,5),
              'max (ms)',round(v['max_tt'],2),'extra stall',round(v['more_stalls_rate']*100,4))
if __name__=='__main__':main()
