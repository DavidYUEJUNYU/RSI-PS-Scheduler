"""Post-confirmation energy identity on each exact dispatch, protocol 13.
No parameter or program selection. Rebuild per-request service, indexed by card
rather than by incoming event. This code does not implement a scheduler.
"""
import os
if __name__=='__main__':
    for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
        os.environ[k]='1'
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse, hashlib
import numpy as np
from numba import njit
from . import splits as cfg, gpu
from .gpu import A,B,C,PA,PB,IDLE,W
from .evaluation import result,compare_payload
from .experiment import check,is_complete,done
from .io import arrays,read,write,dump
from .stats import contrast,write_csv

METHODS=['base','v5','v5_new','expert','frozen_12','online_12']
NAMES=('n','idle','prefill','decode','prefill_seconds','decode_seconds','calls','alone',
       'tt_up','tt_down','tt_worse50','tt_better50','new_stalls','avoided_stalls',
       'more_stalls','fewer_stalls','max_tt_increase','max_stalls_increase',
       'max_tt_index','max_stalls_index','tt_sum','energy','p95','stall_total')
SCENES=gpu.SCENES[:4]

@njit(cache=True,nogil=True)
def replay(t,length,group,route,threshold,charges=None):
    n=len(route)
    assert n==len(t) and n==len(group) and n==len(length)
    delay=np.zeros(n)
    stalls=np.zeros(n,np.int64)
    bins=np.zeros(17,np.int64)
    e_p=0.;e_d=0.;t_p=0.;t_d=0.;wall=60000.
    for j in range(4):
        order=np.flatnonzero(route==j)
        first=0;next_job=0;time=0.;tick=0
        end=np.empty(len(order),np.int64)
        kv=0;total=0
        last_prefill=False
        while first<len(order):
            if first==next_job:time=max(time,t[order[first]])
            size=next_job-first
            if next_job<len(order) and t[order[next_job]]<=time and not last_prefill and size<16:
                req=order[next_job];prompt=length[req]
                kv+=prompt+1;total+=prompt
                ms=PA*prompt+PB
                delay[req]=time+ms-t[req]
                # A prefill is always followed by one batched decode. Affected
                # requests are those already live before the prefill began.
                gap=ms+(A*(size+1)+B*kv+C)
                for h in range(first,next_job):
                    i=order[h]
                    if gap>threshold[group[i]]:
                        stalls[i]+=1
                        if charges is not None:charges[req,group[i]]+=1
                e_p+=W[size+1,total//256]*ms/1000.
                t_p+=ms/1000.
                end[next_job]=tick+127
                next_job+=1;last_prefill=True
            else:
                assert 1<=size<=16
                ms=A*size+B*kv+C
                assert ms<threshold[0]
                e_d+=W[size,total//256]*ms/1000.
                t_d+=ms/1000.
                bins[size]+=1
                kv+=size;tick+=1
                last_prefill=False
                while first<next_job and end[first]==tick:
                    req=order[first];total-=length[req];kv-=length[req]+128
                    first+=1
            time+=ms
        assert total==0 and kv==0 and first==len(order)
        wall=max(time,wall)
    assert np.all(delay>0.) and (bins*np.arange(17)).sum()==n*127
    return delay,stalls,bins,4.*IDLE*wall/1000.,e_p,e_d,t_p,t_d

def summary(inputs,route):
    t,l,g=inputs
    res=replay(t,l,g,route,gpu.LIMITS)
    delay,stalls,hist,ei,ep,ed,_,_=res
    q=np.bincount(g,weights=stalls,minlength=4)/np.maximum(1,127*np.bincount(g,minlength=4))
    check=np.r_[(ei+ep+ed)*1000./(len(route)*128),np.percentile(delay,95),q]
    return res,check

def differences(x,base,a):
    delay,stall,hist,ei,ep,ed,tp,td=x
    t=delay-base[0];s=stall-base[1]
    return [len(t),ei,ep,ed,tp,td,hist.sum(),hist[1],(t>1.e-8).sum(),(t< -1.e-8).sum(),
            (t>50.+1.e-8).sum(),(t< -50.-1.e-8).sum(),s.clip(min=0).sum(),(-s).clip(min=0).sum(),
            (s>0).sum(),(s<0).sum(),np.max(t),np.max(s),np.argmax(t),np.argmax(s),
            delay.sum(),a[0],a[1],stall.sum()]

def compute(root,workers):
    d,ids,db=result(root,'gpu',fields={'raw','actions'})
    assert list(d['scenes'][:4])==list(SCENES)
    assert set(ids['base'])=={0}
    use=sorted(set([i for key in METHODS for i in ids[key]]))
    ix=np.stack([[use.index(v) for v in ids[key]] for key in METHODS])
    selected=[db[d['ids'][j]] for j in use]
    seeds=d['seeds']
    def measure(s):
        a,b=s;sc=SCENES[a];seed=int(seeds[b])
        inputs=gpu.input_gpu(sc,seed)
        reference=None
        values=[];hists=[];ratios=[]
        for j,(p,m,key,opt) in zip(use,selected):
            assert key=='main' and not opt and m in (0,1,2)
            route=gpu.policy_run(sc,seed,p,m)[2]
            h=hashlib.blake2b(np.asarray(route,dtype='<i4').tobytes(),digest_size=8).digest()
            assert int.from_bytes(h,'little')==int(d['actions'][j,a,b])
            y,z=summary(inputs,route)
            if reference is None:
                assert j==0 and m==0
                reference=y
            values.append(differences(y,reference,z));hists.append(y[2]);ratios.append(z)
        err=np.max(np.abs(d['raw'][use,a,b,:6]-np.asarray(ratios)),axis=0)
        assert max(err)<1.e-7,(sc,seed,err)
        return values,hists,err
    summary_shape=(len(SCENES),len(seeds),len(use))
    values=np.empty(summary_shape+(len(NAMES),))
    histogram=np.empty(summary_shape+(17,),dtype=np.int64)
    errors=np.empty(summary_shape[:2]+(6,))
    with ThreadPoolExecutor(workers) as pool:
        for sc in range(len(SCENES)):
            for b,(v,h,e) in enumerate(pool.map(measure,[(sc,k) for k in range(len(seeds))])):
                values[sc,b]=v;histogram[sc,b]=h;errors[sc,b]=e
            print('DECOMPOSE',SCENES[sc],len(seeds),len(use),errors[sc].max(),flush=True)
    return dict(ids=d['ids'][use],ix=ix,seeds=seeds,methods=np.asarray(METHODS),scenes=np.asarray(SCENES),
            fields=np.asarray(NAMES),raw=values,errors=errors,histogram=histogram)

def report(data):
    assert list(data['methods'])==METHODS and list(data['fields'])==list(NAMES)
    source=data['raw']
    # scene, input, method, repetition, statistic
    x=source[:,:,data['ix']]
    vals={};cases=[];rows=[]
    for j,k in enumerate(METHODS):
        tmp={}
        for sc,label in enumerate((*SCENES,'main')):
            z=x[:,:,j] if label=='main' else x[sc:sc+1,:,j]
            v={key:z[...,i] for i,key in enumerate(NAMES)}
            n=v['n'];den=n*128./1000.
            ep=v['prefill'];ed=v['decode'];ei=v['idle']
            np.testing.assert_allclose((ei+ep+ed)/den,v['energy'],atol=2.e-8,rtol=1e-11)
            calls=v['calls'].sum();jobs=n.sum()
            fields=dict(E=float(v['energy'].mean()),by_output=float((ei+ep+ed).sum()/den.sum()),
                 idle=float((ei/den).mean()),prefill=float((ep/den).mean()),decode=float((ed/den).mean()),
                 busy_s=float(((v['prefill_seconds']+v['decode_seconds'])/den).mean()),
                 calls=float((v['calls']/den).mean()),one=float(v['alone'].sum()/calls),
                 batch=float(127.*jobs/calls),decode_ms=float(v['decode_seconds'].sum()*1000./calls),
                 tt_mean=float(v['tt_sum'].sum()/jobs),tt_p95_mean=float(v['p95'].mean()),
                 jobs=int(jobs),mean_stalls=float(v['stall_total'].sum()/jobs))
            for feature in NAMES[8:16]:
                fields[feature]=int(v[feature].sum())
                fields[feature+'_rate']=float(v[feature].sum()/jobs)
            for stem in ['tt','stalls']:
                var=v['max_'+stem+'_increase']
                i,b,r=np.unravel_index(int(var.argmax()),var.shape)
                fields['max_'+stem]=float(var[i,b,r])
                cases.append(dict(method=k,group=label,scene=SCENES[i if label=='main' else sc],
                       rep=int(r),seed=int(data['seeds'][b]),metric=stem,index=int(v['max_'+stem+'_index'][i,b,r]),
                       difference=fields['max_'+stem]))
            tmp[label]=fields
            rows.append(dict(method=k,scene=label,**fields))
        vals[k]=tmp
    costs={}
    for i,k in enumerate(METHODS):
        v=x[:,:,i,:,-3].mean(0).T
        costs[k]=contrast(x[:,:,-1,:,-3].mean(0).T,v,both=True)
    result0=dict(metrics=vals,worst=cases,contrast=costs,errors=data['errors'].max((0,1)).tolist(),
                 policies=len(data['ids']),jobs_unreplicated=int(x[:,:,0,0,0].sum()))
    return result0,rows

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('measure','verify','report'))
    p.add_argument('--source',type=Path,default=cfg.ARCHIVE)
    p.add_argument('--out',type=Path,default=Path('replay/accounting'))
    p.add_argument('--reference',type=Path,default=cfg.ROOT/'study6/accounting')
    p.add_argument('--workers',type=int,default=6)
    a=p.parse_args()
    assert __debug__
    verify=a.phase=='verify'
    if verify:assert a.out.resolve()!=a.reference.resolve()
    check(a.out,'account_'+a.phase)
    folder=a.out/'run'
    if a.phase!='report' and not is_complete(folder):
        data=compute(a.source,a.workers)
        dump(folder/'raw.npz',**data)
        done(folder)
    assert is_complete(folder)
    data=arrays(folder/'raw.npz')
    if verify:
        assert is_complete(a.reference/'run')
        compare_payload(data,arrays(a.reference/'run/raw.npz'))
    res,rows=report(data)
    write(a.out/'results.json',res)
    write_csv(a.out/'service.csv',rows)
    write_csv(a.out/'cases.csv',res['worst'])
    if verify:
        from .replay import identical
        identical(res,read(a.reference/'results.json'))
    for k,v in res['metrics'].items():
        print(k,*(round(v['main'][col],5) for col in ('E','idle','prefill','decode','batch','tt_worse50_rate','more_stalls_rate')))
if __name__=='__main__':main()
