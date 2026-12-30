"""Protocol 12. Distil feasible continuations, then remove the ledger AND the external guide.
No simulation, code selection, validation score or test file enters the distillation loss.
"""
import os
if __name__=='__main__':
    for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
        os.environ[k]='1'
import numpy as np
from pathlib import Path
import hashlib,math,time
from . import splits as cfg
from .composition import Ledger,DRAWS
from .semantic import FREE,VOCAB,ids,allowed,audit_rows
from .io import read,write,dump,arrays,telemetry,sha
from .experiment import is_complete,check,done
from .training import adapt_id,load_writer
from .writer import TEMP,EPS,ROLE
from .generate import configure
from .rewrite import pack,test,report
from .stats import fields,write_csv
from ..learner import fingerprint

LEARN=('copy','imitate','independent','joint')
MODES=LEARN+('initial','base_lm','initial_plain','frozen_plain')
COMP=[('joint',m) for m in MODES+('anchor','expert','base') if m!='joint']+[
      ('copy','initial'),('imitate','initial'),('independent','initial'),('initial','base_lm'),
      ('initial_plain','frozen_plain'),('initial','initial_plain'),('base_lm','frozen_plain')]
def fresh(task):
    start=56000+cfg.TASKS.index(task)*400
    return range(start,start+64)
def shuffle_seed(task,r):return 5010000+cfg.TASKS.index(task)*1000+r
def draw_seed(task,r):return 5050000+cfg.TASKS.index(task)*1000+r
def schedule(task,r):
    rng=np.random.default_rng(shuffle_seed(task,r))
    return np.stack([rng.permutation(DRAWS) for _ in range(3)]).reshape(24,8)
def learning_rate(step):
    return .0003+.0006*(1.+math.cos(math.pi*step/23.))

def material(anchor,record,arm):
    """Returns vocabulary membership matrices, per decision. All use the same grammar."""
    if arm not in LEARN:raise ValueError(arm)
    origin='independent' if arm=='independent' else 'joint'
    rows=record['arms'][origin]['rows']
    source=[anchor]*DRAWS if arm=='copy' else pack(rows)
    seq=np.array([[ids(s) for s in a] for a in source],dtype=np.int64)
    legal=np.zeros((DRAWS,2,len(FREE),len(VOCAB)),dtype=bool)
    target=np.zeros_like(legal)
    for i in range(len(seq)):
        for k in (0,1):
            for j,pos in enumerate(FREE):
                code=tuple(seq[i,k]);opts=allowed(code[:pos])
                legal[i,k,j,list(opts)]=True
                if arm in ('copy','imitate'):target[i,k,j,code[pos]]=True
                else:
                    mask=rows[i+k*DRAWS]['possible'][j]
                    target[i,k,j,list(opts)]=mask
                assert target[i,k,j,code[pos]]
    assert not (target&~legal).any() and target.any(-1).all()
    seal=hashlib.sha256(seq.astype('<i8').tobytes()+legal.tobytes()+target.tobytes()).hexdigest()
    return source,seq,legal,target,seal

def train(w,task,r,anchor,record,arm):
    src,seq,legal,target,seal=material(anchor,record,arm)
    t=w.t
    dev=w.net.device
    inputs=[[w.words(task,0,''),w.words(task,1,'Partner '+ROLE[0]+' = '+a+'.')] for a,_ in src]
    params=list(w.adapt.values())
    opt=t.optim.AdamW(params,lr=.0015,weight_decay=0.)
    alpha=.08 if arm in ('joint','independent') else 0.
    before=adapt_id(w)
    history=[]
    for i,batch in enumerate(schedule(task,r)):
        lr=learning_rate(i)
        for group in opt.param_groups:group['lr']=lr
        # Right padded, no attention from any scored position to a future pad.
        prefix=[text for idx in batch for text in inputs[idx]]
        y=seq[batch].reshape(16,-1)
        exact=t.tensor(y[:,FREE].copy(),device=dev,dtype=t.long)
        token=[p+[w.lex[v] for v in q[:-1]] for p,q in zip(prefix,y)]
        width=max(map(len,token))
        tok=t.tensor([z+[w.token.eos_token_id]*(width-len(z)) for z in token],device=dev)
        ix=t.tensor([[len(p)-1+j for j in FREE] for p in prefix],device=dev)
        active=t.tensor(legal[batch].reshape(16,len(FREE),-1),device=dev,dtype=t.bool)
        ok=t.tensor(target[batch].reshape(16,len(FREE),-1),device=dev,dtype=t.bool)
        opt.zero_grad(set_to_none=True)
        hidden=w.net.model(input_ids=tok,use_cache=False).last_hidden_state
        logits=t.nn.functional.linear(hidden[t.arange(len(tok),device=dev)[:,None],ix],w.dictionary).float()/TEMP
        z=t.softmax(logits.masked_fill(~active,-t.inf),dim=-1)
        z=(1.-EPS)*z+EPS*active.float()/active.sum(-1,keepdim=True)
        mass=(z*ok.float()).sum(-1)
        point=z.gather(2,exact[...,None]).squeeze(-1)
        set_nll=-mass.log().mean()
        token_nll=-point.log().mean()
        loss=set_nll+alpha*token_nll
        loss.backward()
        norm=t.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
        history.append(dict(step=i+1,batch=batch.tolist(),lr=lr,loss=loss.item(),norm=norm.item(),
                     set_nll=set_nll.item(),point_nll=token_nll.item(),valid_mass=float(mass.detach().mean().item())))
    return dict(target_hash=seal,before=before,after=adapt_id(w),plan=history,alpha=alpha,
                average_set=float(target.sum(-1).mean()),vocab=len(VOCAB))

def seedcheck(folder,log,task,r,arm,anchor,teacher,initial):
    _,_,_,target,seal=material(anchor,teacher,arm)
    assert log['target_hash']==seal
    assert fingerprint(arrays(folder/(arm+'.npz')))==log['after']
    assert initial==log['before'] and log['before']!=log['after']
    assert log['average_set']==float(target.sum(-1).mean())
    assert log['alpha']==(.08 if arm in ('independent','joint') else 0.)
    assert len(log['plan'])==24
    for i,(d,b) in enumerate(zip(log['plan'],schedule(task,r))):
        assert d['batch']==b.tolist() and d['step']==i+1
        assert abs(d['lr']-learning_rate(i))<1.e-12
        assert 0<=d['norm']<1.e10 and 0.<d['valid_mass']<=1.+1.e-6
        assert np.isclose(d['loss'],d['set_nll']+log['alpha']*d['point_nll'],rtol=1.e-6,atol=1.e-6)
        assert d['set_nll']<=d['point_nll']+1.e-6
    return True

def inputs(source,examples,t,r):
    from .rewrite import source as current
    ref=cfg.folders(examples,t,r)/'proposal'
    assert is_complete(ref)
    original=read(ref/'draw.json.gz')
    anchor,history=current(source,t,r)
    assert list(anchor)==original['anchor'] and history==original['history']
    seed=cfg.folders(source,t,r)/'online'
    state=arrays(seed/'step10.npz')
    initial=fingerprint({k:v for k,v in state.items() if k.endswith(('_A','_B'))})
    return original,anchor,Ledger(arrays(ref/'probes.npz'),anchor),sha(ref/'draw.json.gz'),initial

def generate(source,examples,out,tasks,model,ref=None,audit_model=False):
    check(out,'distill_'+('gpu_audit' if audit_model else 'verify' if ref else 'train'),model)
    w=load_writer(model) if model else None
    for t in tasks:
        for r in range(cfg.REPS):
            loc=cfg.folders(ref or out,t,r)/'proposal'
            if not ref and is_complete(loc):continue
            tick=time.perf_counter()
            teacher,anchor,ledger,seal,initial=inputs(source,examples,t,r)
            seed=draw_seed(t,r)
            if ref and not audit_model:
                assert is_complete(loc)
                s=read(loc/'draw.json.gz')
                assert s['draw_seed']==seed and s['seed']==shuffle_seed(t,r)
                assert list(anchor)==s['anchor'] and s['teacher']==seal
                for arm,d in s['arms'].items():
                    rows=d['rows']
                    audit_rows(rows,seed,DRAWS)
                    assert d['miss']==[ledger.misses(x) for x in pack(rows)]
                    assert d['show']==(not arm.endswith('plain'))
                    if arm in LEARN:seedcheck(loc,d['train'],t,r,arm,anchor,teacher,initial)
                assert sorted(s['arms'])==sorted(MODES)
                print('Checked',t,r,flush=True)
                continue
            dest=cfg.folders(out,t,r)/'proposal'
            arms={};s=dict(task=t,repeat=r,draw_seed=seed,seed=shuffle_seed(t,r),n=len(ledger.win),
                      setup=time.perf_counter()-tick,teacher=seal,anchor=anchor,arms=arms)
            with telemetry(dest/'power.json'):
                for mode in MODES:
                    start=time.perf_counter()
                    tag='base' if mode in ('base_lm','frozen_plain') else 'online'
                    _,info=configure(w,source,r,(t,tag,None,'mask'))
                    trained=None
                    if mode in LEARN:
                        assert adapt_id(w)==initial
                        trained=train(w,t,r,anchor,teacher,mode)
                        dump(dest/(mode+'.npz'),**w.snapshot())
                        assert trained['before']!=trained['after']
                    train_s=time.perf_counter()-start
                    show=not mode.endswith('plain')
                    start=time.perf_counter()
                    rows=w.generate(t,DRAWS,seed,head=None,show=show)
                    draw_s=time.perf_counter()-start
                    misses=[ledger.misses(x) for x in pack(rows)]
                    arms[mode]=dict(rows=rows,miss=misses,info=info,train=trained,show=show,elapsed=draw_s,fit_s=train_s)
                    if audit_model:
                        old=read(loc/'draw.json.gz')['arms'][mode]
                        if trained:assert trained['after']==old['train']['after']
                        assert pack(old['rows'])==pack(rows)
            write(dest/'draw.json.gz',s)
            done(dest)
            print('DISTILLED',t,r,'seconds',round(time.perf_counter()-tick,2),flush=True)

def results(folder,t):
    d=report(folder,t,modes=MODES,vs=COMP)
    logs=[read(cfg.folders(folder,t,r)/'proposal'/'draw.json.gz')['arms'] for r in range(cfg.REPS)]
    for arm in LEARN:
        records=[s[arm] for s in logs]
        d['metrics'][arm].update(fit_s=float(sum(s['fit_s'] for s in records)),
             steps=sum(len(s['train']['plan']) for s in records),
             mean_target_count=float(np.mean([s['train']['average_set'] for s in records])),
             curve=np.mean([[step['loss'] for step in s['train']['plan']] for s in records],0).tolist())
    return d
def main():
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['train','test','verify','report','audit-model'])
    p.add_argument('--tasks',nargs='+',choices=cfg.TASKS,default=cfg.TASKS)
    p.add_argument('--workers',type=int,default=6)
    p.add_argument('--source',type=Path,default=cfg.ARCHIVE)
    p.add_argument('--examples',type=Path,default=cfg.ROOT/'study6/composition')
    p.add_argument('--out',type=Path,default=Path('replay/distillation'))
    p.add_argument('--reference',type=Path,default=cfg.ROOT/'study6/distillation')
    p.add_argument('--model',type=Path)
    a=p.parse_args()
    if not __debug__:raise RuntimeError('Assertions required')
    gpu=a.phase in ('train','audit-model')
    if gpu and not a.model:p.error('Pass the local Qwen directory')
    ref=a.reference if a.phase in ('verify','audit-model') else None
    if ref:assert a.out.resolve()!=ref.resolve()
    if gpu or ref:generate(a.source,a.examples,a.out,a.tasks,a.model if gpu else None,ref,a.phase=='audit-model')
    if a.phase in ('test','verify'):test(a.out,a.tasks,a.workers,ref,MODES,fresh,'distill')
    if a.phase in ('report','verify'):
        data={t:results(ref or a.out,t) for t in a.tasks}
        write(a.out/'results.json',data)
        write_csv(a.out/'effects.csv',[dict(task=t,comparison=key,**fields(d)) for t,q in data.items() for key,d in q['contrast'].items()])
        if ref:
            from .replay import identical
            gold=read(ref/'results.json')
            identical(data,{k:gold[k] for k in data})
        print('Confirmed model-only distillation',list(data))
if __name__=='__main__':main()
