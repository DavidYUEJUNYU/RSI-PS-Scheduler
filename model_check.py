"""GPU audit: replay Qwen generation, training, ablation and context-free probes."""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
from src.credit import (PROBE,GUIDE,REPS,queries,make_examples,checked_adapter,
                         fingerprint,load,dump,assert_same,OnlineWriter,TYPES,K)
from src.grammar import GrammarWriter

def run(folder,weights,collect=False):
    frozen=load(folder/'frozen.json')
    info=load(folder/'model.json')
    writer=(GrammarWriter if 'grammar' in info else OnlineWriter)(weights)
    if info['revision']!=writer.info['revision']:raise ValueError('model revision')
    counters=[];probes=[];audit=[];measurements=[]
    for sel in frozen:
        arm=sel['arm'];r=sel['rep']
        writer.reset(90500+r)
        files=sorted((folder/'rounds').glob(f'{arm}_{r}_*.json'))
        if len(files)!=5:raise ValueError('wrong step count')
        for f in files:
            row=load(f)
            if fingerprint(writer.snapshot())!=row['before']:raise ValueError('parent '+f.name)
            q=row['query'];seed=row['seed']
            idea=writer.batch([(q,'Diagnosis:')],42,seed)[0]
            assert_same(idea,row['diagnosis'],f)
            qs=queries(q,idea['raw'])
            assert_same(qs,row['queries'],f)
            batch=writer.code(qs,seed+1)
            assert_same(batch,row['batch'],f)
            for y in [idea]+[v for k in TYPES for v in batch[k]]:
                if writer.token.decode(y['tokens'],skip_special_tokens=True)!=y['raw']:
                    raise ValueError('token decoding '+f.name)
            if row['before']!=load(files[0])['before']:
                writer.enable=False
                alt=writer.code(qs,seed+1)
                counters.append(dict(record=f.name,seed=seed+1,off=alt))
                writer.enable=True
            examples=make_examples(row['preference'],qs,batch)
            initial=writer.snapshot()
            stat=writer.learn(examples)
            new=row['after']
            target=checked_adapter(folder,new)
            observed=writer.snapshot()
            # CUDA reductions need not return byte-identical gradients. Audit one
            # transition at a time and explicitly restore its archived endpoint.
            delta=max(float(np.max(abs(target[k]-w))) for k,w in observed.items())
            staterr=max([0.]+[float(np.max(abs(np.array(v)-row['training'][k]))) for k,v in stat.items() if v])
            def displacement(w):
                return np.concatenate([(w[k]-initial[k]).ravel() for k in sorted(w)]).astype('float64')
            u,v=displacement(observed),displacement(target)
            exact=fingerprint(observed)==new
            relative=float(np.linalg.norm(u-v)/max(np.linalg.norm(v),1e-12))
            direction=float(u@v/max(np.linalg.norm(u)*np.linalg.norm(v),1e-20)) if examples else 1.
            metrics=dict(record=f.name,exact=exact,max_entry=delta,max_stat=staterr,
                         relative_l2=relative,cosine=direction)
            measurements.append(metrics)
            print('numerics',metrics,flush=True)
            writer.restore(target)
            audit.append(dict(file=f.name,after=new,generated=2*K+1,pairs=len(examples)//2))
            print(folder.name,f.name,new[:12],len(examples)//2,flush=True)
        if new!=sel['adapter']:raise ValueError('frozen adapter')
        qs=queries(GUIDE+'\n'+PROBE+'\nWrite code.', 'Use the observed state only.')
        seed=941000+r
        on=writer.code(qs,seed)
        writer.enable=False
        off=writer.code(qs,seed)
        writer.enable=True
        if arm=='fixed':assert_same(on,off,'disabled control')
        probes.append(dict(arm=arm,rep=r,seed=seed,adapter=new,queries=qs,on=on,off=off))
    path=folder/'audit.json'
    out=dict(steps=audit,ablation=counters,probes=probes)
    if collect and not (folder/'numeric.json').exists():dump(folder/'numeric.json',measurements)
    if any(m['cosine']<.997 or m['relative_l2']>.08 or m['max_stat']>.03 for m in measurements):
        raise ValueError('Inspect numerical agreement of updates')
    if collect and not path.exists():dump(path,out)
    else:assert_same(out,load(path),path)
    print('PASS',len(audit),'rounds,',len(counters),'conditioned counterfactuals,',len(probes)*K,'probe pairs',flush=True)
    for handle in writer.handles:handle.remove()

if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--model-dir',type=Path,required=True)
    p.add_argument('--source',type=Path,nargs='+',default=[Path('credit'),Path('credit_syntax')])
    p.add_argument('--collect',action='store_true',help='write missing audits for a newly frozen run')
    a=p.parse_args()
    import gc,torch
    for folder in a.source:
        run(folder,a.model_dir,a.collect)
        gc.collect()
        if torch.cuda.is_available():torch.cuda.empty_cache()
