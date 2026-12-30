"""Single held-out replay of the public suites. Only fixed programs from validation are admitted."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import csv,random
from datetime import datetime
import numpy as np
from . import gpu,pack
from . import splits as cfg
from .evaluation import policies,compare_payload
from .io import read,write,dump,sha,arrays
from .experiment import is_complete,done,check
from .lang import compile_pair

def azure(kind,seed):
    with (cfg.ROOT/'study6/service_external'/(kind+'.csv')).open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    origin=datetime.fromisoformat(rows[0]['TIMESTAMP'][:26])
    t=np.array([(datetime.fromisoformat(r['TIMESTAMP'][:26])-origin).total_seconds()*1000 for r in rows])
    raw=np.array([int(r['ContextTokens']) for r in rows],dtype=np.int64)
    length=np.where(raw<=384,256,np.where(raw<=768,512,1024)).astype(np.int64)
    rng=random.Random(int(seed))
    groups=np.array([int(rng.random()*4) for _ in rows],dtype=np.int64)
    assert t.min()==0. and t[-1]>3000000 and np.min(np.diff(t))>=0.
    info=dict(n=len(t),seconds=t[-1]/1000,below=int((raw<256).sum()),above=int((raw>1024).sum()),
              length_counts=[int((length==k).sum()) for k in (256,512,1024)],
              original_generated=sum(int(r['GeneratedTokens']) for r in rows))
    return (t,length,groups),info

def replay_service(book,workers):
    db=policies(book['db'])
    keys=['base','v5','v5_new','hand','expert','engine','frozen_12','uniform_12','online_12','lora_12',
          'masked_12','stable_12','search_online','search_prompt','search_blind','nodiag_12']
    index=np.array([[r[a] for a in keys] for r in book['picked']])
    unique=np.unique(index)
    conditions=('conv','code');seeds=list(range(32000,32016))
    out=np.empty((len(conditions),len(seeds),len(unique),14),np.float64)
    events=np.empty((len(conditions),len(seeds),len(unique)),np.uint64)
    info={}
    import hashlib
    thr=np.array(gpu.ALT['main'])
    with ThreadPoolExecutor(workers) as e:
        for i,kind in enumerate(conditions):
            for j,s in enumerate(seeds):
                inputs,info[kind]=azure(kind,s)
                ref=gpu.simulate6(*inputs,0,gpu.EMPTY,gpu.PARAM,np.empty((1,4),np.int64),thr,gpu.DUMMY)
                def calc(k):
                    p,m,cal,opt=db[k]
                    assert cal=='main' and not opt
                    z=ref if m==0 else gpu.simulate6(*inputs,m,compile_pair(p),gpu.DEPLOY if m==2 else gpu.PARAM,ref[3],thr,gpu.DUMMY)
                    cost,v,act,_,d=z
                    assert len(act)==len(inputs[0])
                    h=hashlib.blake2b(np.asarray(act,dtype='<i4').tobytes(),digest_size=8).digest()
                    return [cost,*v,*d[:8]],int.from_bytes(h,'little')
                result=list(e.map(calc,unique))
                raw,hs=zip(*result);out[i,j]=np.asarray(raw);events[i,j]=np.array(hs,dtype=np.uint64)
            print('external service',kind,len(unique),len(seeds),flush=True)
    return dict(names=np.array(keys),index=index,ids=unique,raw=out,h=events,seeds=np.array(seeds),scenes=np.array(conditions)),info

def published(suite,items,cap):
    """Independent port of the OR and Weibull priorities in the DeepMind example.
    See study6/packing_external/NOTICE.md and LICENSE-Apache.txt. The valid list
    includes ALL spare bins in the Weibull case where first differences matter.
    """
    bins=np.full(len(items),cap,dtype=np.int64)
    action=np.empty_like(items)
    for k,item in enumerate(items):
        valid=np.flatnonzero(bins>=item)
        a=bins[valid]
        if suite=='OR3':
            cut=np.array([2,3,5,7,9,12,15,21])
            weight=np.array([4.,3.,2.,1.,.9,.95,.97,.98,.99])
            v=weight[np.searchsorted(cut,a-item,side='left')]
        elif suite=='Weibull5k':
            v=(a-a.max())**2/item+a**2/(item**2)
            v+=a**2/(item**3)
            v[a>item]*=-1
            v[1:]=np.diff(v)
        else:raise ValueError(suite)
        winner=int(valid[v.argmax()])
        action[k]=winner
        bins[winner]-=item
    # All empty openings have equal capacity. Some priority differences select
    # the second spare slot, so validate physical bin identifiers directly.
    sizes=np.bincount(action,weights=np.asarray(items,dtype=float),minlength=len(bins))
    assert np.array_equal(sizes,bins*0+cap-bins)
    assert np.all(bins>=0) and len(action)==len(items)
    return int((bins<cap).sum()),action

def replay_public(book,workers):
    db=policies(book['db'])
    keys=['base','first_fit','worst_fit','expert','search_online','search_prompt','search_urn']
    keys+=sorted(k for k in book['picked'][0] if k.endswith('_12'))
    direct=['online','from_gpu','from_cache','lora_gpu','lora_cache','frozen','fresh2','gpu2','cache2']
    index=np.array([[r[a] for a in keys]+[d[a][0] for a in direct] for r,d in zip(book['picked'],book['direct'])])
    keys+=[a+'_raw_one' for a in direct]
    unique=np.unique(index)
    seq=list(pack.external());names=[s for s,_,_,_ in seq]
    assert names==['OR3']*20+['Weibull5k']*5
    # Store full action vectors for every evaluated policy, not just the average.
    out=np.empty((len(seq),len(unique)+1),dtype=np.int64)
    witnesses=[]
    with ThreadPoolExecutor(workers) as e:
        for i,(suite,title,c,items) in enumerate(seq):
            assert np.all((items>0)&(items<=c))
            def calc(k):
                p,m,key,opt=db[k]
                z=pack.pack6(items,c,m,compile_pair(p),pack.DUMMY)
                bins=int(z[0])
                assert pack.valid(items,c,z[2])==bins
                return bins,z[2]
            rows=list(e.map(calc,unique))
            rows.append(published(suite,items,c))
            out[i]=[row[0] for row in rows]
            witnesses.append(np.stack([row[1] for row in rows]).astype(np.int16))
    lower=np.array([(int(sum(a))+c-1)//c for _,_,c,a in seq])
    best=out[:,list(unique).index(0)]
    assert np.all(out>=lower[:,None])
    for sl,target in [(slice(0,20),(201.2,212.,207.45)),(slice(20,25),(1987.8,2067.,2001.4))]:
        result=(lower[sl].mean(),best[sl].mean(),out[sl,-1].mean())
        print('external published check',result,target,flush=True)
        np.testing.assert_allclose(result,target,rtol=0,atol=1.e-9)
    return dict(names=np.array(keys),index=index,ids=unique,raw=out,lower=lower,actions=np.concatenate(witnesses,axis=1),
                offsets=np.cumsum([0]+[len(q[-1]) for q in seq]),scenes=np.array(names),
                instances=np.array([q[1] for q in seq])),dict(reference='last column')

def run(root,out,tasks,workers=6,reproduce=False):
    root,out=Path(root),Path(out)
    check(out,'external_'+'_'.join(tasks))
    for task in tasks:
        if task=='cache':continue
        src=root/task/'validation';loc=out/task/'public'
        if not reproduce and is_complete(loc):continue
        assert is_complete(src)
        book=read(src/'book.json.gz')
        payload,info=(replay_service if task=='gpu' else replay_public)(book,workers)
        if reproduce:
            compare_payload(payload,arrays(root/task/'public'/'test.npz'))
            assert info==read(root/task/'public'/'meta.json')['input']
        dump(loc/'test.npz',**payload)
        write(loc/'meta.json',dict(input=info,source=sha(src/'book.json.gz')))
        done(loc)
