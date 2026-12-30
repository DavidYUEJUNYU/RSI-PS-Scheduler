"""Frozen-state substitutions of observable model diagnoses (protocol 07).
No branch changes a later checkpoint. Offline scores never enter a call to Qwen.
"""
from pathlib import Path
from contextlib import ExitStack
from itertools import product
import numpy as np
from numba import njit
from . import splits as cfg
from .bench import utility,Panel
from .lang import FIELDS,compile_pair,score,LIM
from .semantic import Head,audit_rows
from .writer import hint
from .training import adapt_id,restore,load_writer
from .experiment import done,check,is_complete
from .evaluation import compare_payload
from .io import read,write,dump,arrays,sha,telemetry,utc

ARMS=['self','parent','other','field']
def source(root,t,r):
    p=cfg.folders(root,t,r)/'online'
    assert is_complete(p)
    return p,read(p/'history.json.gz')
def notes(row,other):
    a,b=row['parent']
    head='Current pair: '+a+' and '+b+'.'
    proposal=' Proposed repair: reduce response to '
    return {'self':head+' '+hint(row['idea']), 'parent':head,
            'other':head+' '+hint(other['idea']),'field':head+proposal+row['idea']['field']+'.'}
def split(t,r):
    j=34000+cfg.TASKS.index(t)*400+20*r
    return (range(j,j+8),range(j+10,j+18))

def diagnostic_sample(root,out,model,tasks,begin=0,end=cfg.REPS):
    """One pass for exact checks and all controls. Check all ten updates of each requested seed."""
    root,out=Path(root),Path(out)
    check(out,'diagnosis_gpu_'+'_'.join(tasks),model)
    w=load_writer(model)
    for t in tasks:
        for r in range(begin,end):
            loc=out/t/'diagnosis'/f'r{r:02}'
            if is_complete(loc):continue
            folder,log=source(root,t,r)
            _,twin=source(root,t,r^1)
            attempts=[]
            with telemetry(loc/'power.json'):
                for step,(row,peer) in enumerate(zip(log['history'],twin['history'])):
                    if step:
                        h=restore(w,folder/f'step{step:02}.npz')
                    else:
                        w.reset(log['seed'])
                        h=Head(arrays(folder/'step01.npz')['obs'])
                    assert adapt_id(w)==row['before']
                    base=row['idea']
                    clone=w.explain(base['prompt'],base['seed'])
                    prompt=notes(row,peer)
                    assert prompt['self']==row['note']
                    n=log['n']
                    def sample(arm):
                        return w.generate(t,n,row['code_seed'],h,row['parent'],note=prompt[arm],explore=True)
                    ref=sample('self')
                    control={tag:sample(tag) for tag in ARMS[1:]}
                    diff=max(float(np.max(np.abs(np.array(x)-y))) for a,b in zip(ref,row['rows'])
                             for x,y in zip(a['p'],b['p']))
                    exact_codes=sum(x['code']==y['code'] for x,y in zip(ref,row['rows']))
                    grad=row['gradient']
                    update=w.update(t,row['train'],lr=grad['lr'],steps=log['steps'])
                    loss_max=max([abs(x-y) for x,y in zip(grad['loss'],update['loss'])]+[0.])
                    norms_max=max([abs(x-y) for x,y in zip(grad['norm'],update['norm'])]+[0.])
                    adapt=adapt_id(w)
                    official=arrays(folder/f'step{step+1:02}.npz')
                    wmax=float(max(np.abs(v-official[k]).max() for k,v in w.snapshot().items()))
                    info=dict(step=step+1,fields_equal=clone['field']==base['field'],tokens_equal=clone['tokens']==base['tokens'],
                              regenerated=clone,exact_codes=exact_codes,probability_max_error=diff,after=adapt,
                              exact_update=adapt==row['after'],loss_max_error=loss_max,norm_max_error=norms_max,
                              official=row['after'],weight_max_error=wmax,grad=update,
                              prompt=prompt,rows=control)
                    if diff>0 or exact_codes!=2*n:info['regenerated_rows']=ref
                    attempts.append(info)
                write(loc/'diagnosis.json.gz',dict(when=utc(),task=t,rep=r,source=sha(folder/'history.json.gz'),
                        other=r^1,env=w.info,rounds=attempts))
            done(loc)
            print('DIAG',t,r,'exact',sum(q['exact_codes'] for q in attempts),'codes',
                  sum(q['tokens_equal'] for q in attempts),'diagnoses',
                  sum(q['exact_update'] for q in attempts),'updates',flush=True)

@njit(cache=True)
def sensitivity(p,obs,k):
    n=obs.shape[1]
    stack=np.zeros(LIM)
    rates=np.zeros(2)
    for i in range(n):
        v=obs[:8,i].copy()
        b=obs[8:,i].copy()
        alt=v.copy()
        alt[k]=obs[k,(i+1)%n]
        for j in range(2):
            ref=0. if j==1 else score(p[j],b,stack)
            rates[j]+=(score(p[j],v,stack)>ref)!=(score(p[j],alt,stack)>ref)
    return rates/n

def pair_codes(rows,n,seed):
    audit_rows(rows,seed,n)
    return tuple((a['code'],b['code']) for a,b in zip(rows[:n],rows[n:]))

def check_substitution(row,twin,info,n):
    assert info['prompt']==notes(row,twin)
    ref=info.get('regenerated_rows',row['rows'])
    audit_rows(ref,row['code_seed'],n)
    assert info['step']==row['step'] and info['official']==row['after']
    assert info['exact_update']==(info['official']==info['after'])
    assert info['tokens_equal']==(info['regenerated']['tokens']==row['idea']['tokens'])
    assert info['fields_equal']==(info['regenerated']['field']==row['idea']['field'])
    assert info['exact_codes']==sum(a['code']==b['code'] for a,b in zip(ref,row['rows']))
    if info['exact_update']:assert info['weight_max_error']==0.
    assert info['grad']['steps']==row['gradient']['steps']
    return [pair_codes(row['rows'] if arm=='self' else info['rows'][arm],n,row['code_seed']) for arm in ARMS]

def assess(root,out,tasks,workers=6,reproduce=False):
    root,out=Path(root),Path(out)
    check(out,'diagnosis_assess_'+'_'.join(tasks))
    for t in tasks:
        dest=out/t/'diagnosis_test'
        if not reproduce and is_complete(dest):continue
        for r in range(cfg.REPS):
            path=root/t/'diagnosis'/f'r{r:02}'
            assert is_complete(path)
            folder,x=source(root,t,r)
            _,twin=source(root,t,r^1)
            record=read(path/'diagnosis.json.gz')
            assert record['source']==sha(folder/'history.json.gz')
            assert record['other']==r^1 and record['task']==t and record['rep']==r
            obs=arrays(folder/'step01.npz')['obs']
            n=x['n']
            pooled=[];pen=[];react=[];programs=[];parents=[];ties=[];audit=[]
            with ExitStack() as st:
                benches=[st.enter_context(Panel(t,rg,workers=workers,limit=800)) for rg in split(t,r)]
                for j,(row,other,probe) in enumerate(zip(x['history'],twin['history'],record['rounds'])):
                    trials=check_substitution(row,other,probe,n)
                    k=FIELDS.index(row['idea']['field'])
                    ties.append(int(row['idea']['field']==other['idea']['field']))
                    candidates=[c for g in trials for c in g]
                    rank,gate=row['selected']
                    denied=next((p for p in product(range(2*n+1),repeat=2)
                             if p!=(0,0) and p!=(rank,gate)),None)
                    reject=(row['grid'][0][denied[0]],row['grid'][1][denied[1]])
                    all_codes=[tuple(row['parent']),tuple(row['child']),reject]+candidates
                    raw=[];digests=[]
                    for b in benches:
                        v,h=b.run(all_codes)
                        raw.append(b.summarize(v));digests.append(h)
                    arr=np.stack(raw)
                    parents.append(arr[:,:3]);audit.append(np.stack(digests))
                    pooled.append(arr[:,3:].reshape(2,len(ARMS),n,-1))
                    programs.append(trials)
                    react.append([[sensitivity(compile_pair(p),obs,k) for p in g] for g in trials])
            payload=dict(arms=np.array(ARMS),seeds=np.array([list(rg) for rg in split(t,r)]),examples=np.array(programs),
                         scores=np.stack(pooled),replay=np.stack(parents),actions=np.stack(audit),field_effect=np.array(react),same=np.array(ties))
            assert len(pooled)==cfg.STEPS
            filename=f'r{r:02}.npz'
            if reproduce:compare_payload(payload,arrays(root/t/'diagnosis_test'/filename))
            dump(dest/filename,**payload)
            if r%4==3:print('CHECK_DIAG',t,r+1,flush=True)
        done(dest)

def digest(root,t):
    from .stats import contrast
    base=Path(root)/t
    folder=base/'diagnosis_test'
    assert is_complete(folder)
    rows=[];records=[]
    for r in range(cfg.REPS):
        rows.append(arrays(folder/f'r{r:02}.npz'))
        path=base/'diagnosis'/f'r{r:02}'
        q=read(path/'diagnosis.json.gz')
        records.extend(q['rounds'])
    verification={k:sum(v[k] for v in records) for k in ('exact_codes','fields_equal','tokens_equal','exact_update')}
    verification.update({k:max(v[k] for v in records) for k in ('probability_max_error','loss_max_error','norm_max_error','weight_max_error')})
    verification.update(total=len(records),programs=len(records)*cfg.WIDTH*2)
    raw=np.stack([row['scores'] for row in rows]) # repeats, rounds, panels, arms, submissions, columns
    ev=utility(raw).mean((1,2,4))
    physical=raw[...,0].mean((1,2,4))
    cue=np.stack([row['field_effect'] for row in rows]).mean((1,3,4))
    programs=np.stack([row['examples'] for row in rows])
    stats={}
    for j,name in enumerate(ARMS):
        def paired(v,pp=False):
            x=v[:,0];y=v[:,j]
            if name=='other':
                x=x.reshape(-1,2).mean(1);y=y.reshape(-1,2).mean(1)
            return contrast(y,x,inc=True) if pp else contrast(x,y)
        stats[name]=dict(cost=float(physical[:,j].mean()),objective=float(ev[:,j].mean()),cue=float(cue[:,j].mean()),
              changed=float((programs[:,:,0]!=programs[:,:,j]).mean()),pair_changed=float((programs[:,:,0]!=programs[:,:,j]).any(-1).mean()),
              unsafe=float((raw[:,:,:,j,:,2]>1.+1.e-10).mean()),violation=float(raw[:,:,:,j,:,3].mean()),
              saving=paired(physical),penalized=paired(ev),cue_reduction_pp=paired(cue,True))
    test=np.stack([row['replay'] for row in rows])
    accept=(test[:,:,:,1,0]!=test[:,:,:,0,0]).any(2)
    true=np.array([[row['child']!=row['parent'] for row in source(root,t,r)[1]['history']] for r in range(cfg.REPS)])
    cost=test[...,0].mean(2)
    gain=cost[:,:,0]-cost[:,:,1]
    objective=utility(test).mean(2)
    change=objective[:,:,0]-objective[:,:,1]
    summary=dict(adopted=int(true.sum()),stalled=int((~true).sum()),unequal_on_new=int(accept.sum()),
             cheaper=int((gain>1.e-8).sum()),dearer=int((gain< -1.e-8).sum()),
             penalized_win=int((change>1.e-8).sum()),penalized_loss=int((change< -1.e-8).sum()),
             cheaper_rejection=int((cost[:,:,2]<cost[:,:,0]-1.e-8).sum()),
             average=float(gain[true].mean()) if true.any() else None,
             delta=gain.tolist(),child_cost=cost[:,:,1].tolist(),old_cost=cost[:,:,0].tolist(),
             reject_cost=cost[:,:,2].tolist(),accepted=true.tolist())
    return dict(verify=verification,arms=stats,same_field=float(np.mean([r['same'] for r in rows])),followup=summary)
