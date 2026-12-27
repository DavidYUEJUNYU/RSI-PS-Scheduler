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
    counters=[];probes=[];audit=[]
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
            stat=writer.learn(examples)
            assert_same(stat,row['training'],f)
            new=fingerprint(writer.snapshot())
            if new!=row['after']:raise ValueError('gradient replay '+f.name)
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
    if collect and not path.exists():dump(path,out)
    else:assert_same(out,load(path),path)
    print('PASS',len(audit),'rounds,',len(counters),'conditioned counterfactuals,',len(probes)*K,'probe pairs',flush=True)

if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--model-dir',type=Path,required=True)
    p.add_argument('--source',type=Path,nargs='+',default=[Path('credit'),Path('credit_syntax')])
    p.add_argument('--collect',action='store_true',help='write missing audits for a newly frozen run')
    a=p.parse_args()
    for folder in a.source:run(folder,a.model_dir,a.collect)
