"""Predeclared extension after the main experiment. Same programs, different safeguards."""
import os
if __name__=='__main__':
    for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
        os.environ[k]='1'
from pathlib import Path
import numpy as np
from . import gpu,splits as cfg
from .bench import Panel,policy
from .evaluation import registers,policies,compare_payload,score_unique
from .experiment import is_complete,check,done
from .io import arrays,read,write,sha,dump
from .stats import contrast,fields,write_csv

def options(low=3.38,cap=60.,limit=115.,minimum=3.,light=.90,medium=.70,threshold=5.2,first=1.2,
            queue=105.,spike=2.5,urgency=12.,cut=2.62,slow=0.,fraction=.03,trigger=0.,balance=12.,steady=0.):
    t=np.r_[gpu.DEPLOY,low,cap,limit,minimum,slow,fraction,trigger,balance,steady]
    t[10]=light;t[12]=medium;t[14]=threshold;t[2]=first;t[19]=queue;t[18]=spike;t[11]=urgency;t[1]=cut
    return t

def pool(taskroot):
    path=taskroot/'gpu'/'validation'
    assert is_complete(path)
    data=read(path/'book.json.gz');old=policies(data['db'])
    codes={}
    for name in ['online_12','frozen_12','v5','uniform_12','masked_12','lora_12','head_12','stable_12','search_online']:
        iv=[z[name] for z in data['picked']]
        if 0 in iv:raise AssertionError('Fallback would require distinct treatment')
        codes[name]=[old[j][0] for j in iv]
    return codes

def reduction(C,B):
    return 100*(1-C/B)

def summarize(z,ref):
    cost=z[...,0]
    base=ref[...,0]
    delta=z[:,:, :,1:6]-ref[None,...,1:6]
    failed=(delta>np.r_[50,.005,.005,.005,.005]+1.e-10)
    flag=failed.any(-1)
    mass=ref[...,6]
    equal=reduction(cost[:,:4].mean(),base[:4].mean())
    pooled=reduction((cost[:,:4]*mass[:4]).mean(),(base[:4]*mass[:4]).mean())
    did=delta.mean((0,2))
    return dict(saving=float(equal),pooled=float(pooled),cost=float(cost[:,:4].mean()),
                scene_save=reduction(cost.mean((0,2)),base.mean(1)).tolist(),counts=flag.sum((0,2)).tolist(),
                by_indicator=failed.sum((0,2)).tolist(),input_failures=flag.any(0).sum(1).tolist(),
                worst_delay=delta[...,0].max((0,2)).tolist(),worst_excess=(100*delta[...,1:].max((0,2))).tolist(),
                tt=did[:,0].tolist(),risk=(did[:,1:]*100).tolist(),
                high_percentile=np.percentile(delta[:,2,:,0],[5,50,90,95,99,99.9,100]).tolist(),
                traces=int(z.shape[2]),repetitions=int(len(z)),all_mean_feasible=bool(
                    (delta.mean(2)<=np.r_[50,.005,.005,.005,.005]+1.e-10).all()),
                interventions=z[...,14].mean((0,2)).tolist(),share=z[...,7].sum((0,2)).tolist())

def designs(phase):
    opts={'primary':None}
    if phase==1:
        for n in (0,4,7):
            for d,lim in [(32,108),(45,116),(65,125),(80,134)]:
                opts[f'w{d}n{n}']=options(cap=d,limit=lim,minimum=n)
        return opts
    if phase==2:
        for slow in (116.,130.,138.):
            for frac in (.0,.015,.03):
                opts[f's{slow}_f{frac}']=options(cap=0.,slow=slow,fraction=frac)
        for light in (.0,.9,1.5,2.,2.5,3.38):
            opts[f'low{light}']=options(low=light,cap=0.,light=.97,medium=.89,slow=125.,fraction=.02)
        return opts
    if phase==3:
        for limit in (125.,130.,135.):
            for quota in (.0,.01,.014):
                opts[f'tt{limit}quota{quota}']=options(low=3.38,light=.98,medium=.96,cap=0.,slow=limit,
                                                       fraction=quota)
        for cut in (2.62,3.05):
            for rise in (2.,3.,4.,5.2):
                opts[f'cut{cut}rise{rise}']=options(low=3.38,cap=0.,cut=cut,threshold=rise,light=.98,medium=.96,
                                                 slow=132.,fraction=.01)
        return opts
    if phase==4:
        for trigger in (8,12,16):
            for balance in (0,8,30,90):
                v=options(low=3.38,cut=3.,threshold=4.3,light=.96,medium=.82,
                          cap=0.,slow=134.,fraction=.018)
                # Dedicated saturation assignment was inactive in all main results.
                v[16]=trigger;v[17]=balance
                opts[f'sat{trigger}w{balance}']=v
        return opts
    if phase==5:
        for trigger in (5,7,9):
            for delay in (0.,142.):
                for balance in (8.,20.):
                    opts[f'g{trigger}s{delay}w{balance}']=options(low=3.38,cut=2.95,light=.975,medium=.94,
                                 threshold=5.2,cap=0,slow=delay,fraction=.02,trigger=trigger,balance=balance)
        return opts
    if phase==6:
        for trigger in (7,8,9):
            for balance in (6.,10.):
                for steady in (0.,9.8):
                    opts[f'h{trigger}w{balance}base{steady}']=options(low=3.38,cut=2.95,light=.975,medium=.90,
                            threshold=5.2,cap=0.,slow=0.,fraction=.01,trigger=trigger,balance=balance,steady=steady)
        return opts
    if phase==7:
        for low in (3.38,3.8,4.2):
            for med in (.9,.96):
                for trigger in (7.,8.):
                    opts[f'low{low}m{med}g{trigger}']=options(low=low,cut=3.,light=.97,medium=med,
                            threshold=5.2,cap=0.,trigger=trigger,balance=7.,steady=9.8)
        return opts
    raise ValueError(phase)

def develop(root,out,workers,phase,begin,size,reps):
    assert 50000<=begin and begin+size<=51000
    check(out,'development_delays_'+str(phase))
    codes=pool(root)['online_12'][:reps]
    place=out/f'pilot{phase}_{begin}_{size}_{reps}'
    opts=designs(phase)
    metrics={}
    with Panel('gpu',range(begin,begin+size),gpu.SCENES,workers=workers,limit=0) as p:
        for name,v in opts.items():
            items=[policy('gpu',a,mode=2 if v is None else 4,opt=v) for a in codes]
            raw,dig=p.matrix(items)
            result=summarize(raw,p.ref)
            result.update(options=None if v is None else v.tolist())
            metrics[name]=result
            print(name,np.round([result['saving'],result['pooled'],*result['scene_save'][:4]],3),
                   result['counts'],np.round(result['worst_delay'],1),np.round(np.max(result['worst_excess']),4),flush=True)
        write(place/'metrics.json',metrics)
        write(place/'inputs.json',dict(seeds=list(p.seeds),scenes=p.scenes,policies=codes))
        done(place)

def locked():
    return options(low=3.8,cut=3.,light=.97,medium=.90,threshold=5.2,cap=0.,
                   trigger=8.,balance=7.,steady=9.8)

def chart(root):
    codes=pool(root);n=cfg.REPS
    db,add=registers('gpu')
    final=locked()
    index={'base':[0]*n}
    for variant,opt in [('primary',None),('protected',final)]:
        for k in ('online_12','frozen_12','v5','uniform_12','lora_12','masked_12','head_12','search_online',
                  'hand','expert','engine'):
            if k in codes:ps=codes[k]
            else:ps=[{'hand':gpu.HAND,'expert':gpu.EXPERT,'engine':('0','0')}[k]]*n
            index[variant+'_'+k]=[add(p,mode=4 if opt is not None else 2,opt=opt) for p in ps]
    index['old']=[add(p,mode=1) for p in codes['v5']]
    for removal,values in [('no_balance',{26:0.}),('no_rate',{28:0.}),('no_debt',{10:.90,12:.70}),
                             ('no_low_change',{20:.65*5.2,1:2.62}),('no_wait',{27:1.e6})]:
        opt=final.copy()
        for k,v in values.items():opt[k]=v
        index[removal]=[add(p,mode=4,opt=opt) for p in codes['online_12']]
    return dict(options=final.tolist(),db=db,index=index,picks=sha(root/'gpu/validation/book.json.gz'))

def test(root,out,workers,ref=None):
    check(out,'verify_latency' if ref else 'confirmation_latency')
    path=out/'test'
    if not ref and is_complete(path):return
    book=chart(root)
    # Resolve old programs from the frozen source validation set. All new seeds are shared.
    if ref:
        from .replay import identical
        assert is_complete(ref/'test')
        identical(book,read(ref/'test'/'book.json.gz'))
    write(path/'book.json.gz',book)
    db=policies(book['db'])
    with Panel('gpu',range(53000,53512),gpu.SCENES,workers=workers,limit=0) as p:
        for j in range(0,len(db),32):
            name=f'part{j:03}.npz'
            d=score_unique(p,db,list(range(j,min(len(db),j+32))),True)
            if ref:compare_payload(d,arrays(ref/'test'/name))
            dump(path/name,**d)
            print('LATENCY',min(len(db),j+32),len(db),flush=True)
    done(path)

def outcomes(folder):
    path=folder/'test'
    assert is_complete(path)
    book=read(path/'book.json.gz')
    payload=[arrays(f) for f in sorted(path.glob('part*.npz'))]
    assert np.concatenate([z['ids'] for z in payload]).tolist()==list(range(len(book['db'])))
    data=np.concatenate([z['raw'] for z in payload]);ref=payload[0]['ref']
    index=book['index'];m={};cost={};cuts={};fail=[]
    seeds=payload[0]['seeds']
    assert seeds.tolist()==list(range(53000,53512))
    for name,idx in index.items():
        z=data[np.array(idx)]
        y=summarize(z,ref);m[name]=y
        cost[name]=z[:,:4,:,0].mean(1)
        cuts[name]=(z[...,1:6]-ref[None,...,1:6]>np.r_[50,.005,.005,.005,.005]+1.e-10).any(-1)
        for r,s,i in np.argwhere(cuts[name]):
            delta=z[r,s,i,1:6]-ref[s,i,1:6]
            fail.append(dict(method=name,rep=int(r),scene=gpu.SCENES[s],seed=int(seeds[i]),
                delay_ms=float(delta[0]),max_increase_pp=float(100*max(delta[1:]))))
    comp={};failure={}
    def paired(a,b,key):
        comp[key]=dict(method=a,reference=b,**contrast(cost[a],cost[b],both=True))
        x,y=cuts[a],cuts[b]
        failure[key]=dict(persistent=(x&y).sum((0,2)).tolist(), new=(x&~y).sum((0,2)).tolist(),
                     fixed=(~x&y).sum((0,2)).tolist(),both_pass=(~x&~y).sum((0,2)).tolist())
    for k in index:
        if k.startswith('primary_'):
            a=k[len('primary_'):]
            paired('protected_'+a,k,'controller_'+a)
        paired('protected_online_12',k,'vs_'+k)
    return dict(metrics=m,contrast=comp,transitions=failure,violations=fail,seeds=seeds.tolist(),options=book['options'])

def final(a):
    ref=a.reference if a.phase=='verify' else None
    if ref:assert a.out.resolve()!=ref.resolve()
    if a.phase in ('verify','test'):test(a.source,a.out,a.workers,ref)
    result=outcomes(ref or a.out)
    write(a.out/'results.json',result)
    write_csv(a.out/'effects.csv',[dict(comparison=k,**fields(z)) for k,z in result['contrast'].items()])
    write_csv(a.out/'risk.csv',result['violations'])
    if ref:
        from .replay import identical
        identical(result,read(ref/'results.json'))
    for k,v in result['metrics'].items():
        print(k,round(v['saving'],3),round(v['pooled'],3),v['counts'],round(v['worst_delay'][2],1))

def main():
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['develop','test','verify','report'])
    p.add_argument('--source',type=Path,default=cfg.ARCHIVE)
    p.add_argument('--out',type=Path,default=Path('replay/latency'))
    p.add_argument('--reference',type=Path,default=cfg.ROOT/'study6/latency')
    p.add_argument('--workers',type=int,default=5)
    p.add_argument('--step',type=int,default=1)
    p.add_argument('--begin',type=int,default=50000)
    p.add_argument('--size',type=int,default=96)
    p.add_argument('--reps',type=int,default=8)
    a=p.parse_args()
    assert __debug__
    if a.phase=='develop':develop(a.source,a.out,a.workers,a.step,a.begin,a.size,a.reps)
    else:final(a)

if __name__=='__main__':main()
