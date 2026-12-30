"""Protocol 17. Learn from suffix feasibility under prefixes the *current* Qwen proposes.
All experiments are local. No cost on a confirmation input is visible to fit().
"""
import os
if __name__=='__main__':
    for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[k]='1'
from pathlib import Path
import argparse, math, time
import numpy as np
from . import splits as cfg
from ..learner import fingerprint
from .experiment import check,done,is_complete
from .training import load_writer,adapt_id
from .distill import inputs,learning_rate
from .writer import TEMP,EPS,ROLE
from .composition import DRAWS,Bound,restrict
from .semantic import allowed,ids,FREE,VOCAB,draw,uniforms,audit_rows
from .generate import configure
from .rewrite import report,test,pack
from .io import read,write,arrays,dump,sha,telemetry,utc
from .first_error import first
from .stats import mean_ci,fields,write_csv

STEPS,BATCH,WIDTH=24,8,2*len(FREE)
GROUPS=('static','refresh','future')
PLAIN=GROUPS+('joint','copy','initial','frozen')
ARMS=PLAIN+('head','base_plain')+tuple('head_'+a for a in GROUPS)
VS=[('refresh','static'),('future','refresh'),('future','static')]
VS+=[(a,b) for a in GROUPS for b in ('joint','copy','initial','frozen','anchor','expert','base')]
VS+=[('head_'+a,b) for a in GROUPS for b in ('head','base_plain','anchor','expert','base')]
VS+=[('head','base_plain'),('joint','initial'),('initial','frozen'),('copy','initial')]
LOCATION=cfg.ROOT/'study6'

def fresh(t):
    a=65000+400*cfg.TASKS.index(t)
    return range(a,a+64)
def seed(t,r,final=False):
    return (7300000 if final else 7200000)+10000*cfg.TASKS.index(t)+100*r

def leave_one_out(cost):
    """Future risk only. The baseline for path a never uses its own future."""
    assert cost.ndim==2 and cost.shape[0]>1
    past=cost.cumsum(1)
    other=past[:, -1:]-past
    return other-(other.sum(0,keepdims=True)-other)/(cost.shape[0]-1.)

def path_stats(mass):
    z=np.asarray(mass,np.float64)
    assert z.ndim==2 and z.shape[1]==WIDTH and np.all(z>0.) and np.all(z<=1.+1.e-6)
    pieces=-np.log(z)
    bp=pieces.sum(1)
    value=float(np.exp(-bp).mean())
    assert bp.mean()+1.e-10>=-math.log(value)
    return dict(bound=float(bp.mean()),estimate=value,empirical_gap=float(bp.mean()+math.log(value)))

def trajectory(rows):
    """Compact recording of code, grammar probabilities and viable next tokens."""
    n=len(rows)//2; assert n*2==len(rows)
    tok=np.array([ids(v['code']) for v in rows],np.int16)
    prob=np.zeros((2*n,len(FREE),len(VOCAB)),np.float64)
    accept=np.zeros(prob.shape,np.bool_)
    legal=np.zeros(prob.shape,np.bool_)
    for j,row in enumerate(rows):
        for z,ix in enumerate(FREE):
            opts=list(allowed(tuple(tok[j,:ix])))
            prob[j,z,opts]=row['unconstrained'][z]
            accept[j,z,opts]=row['possible'][z]
            legal[j,z,opts]=True
    return dict(tok=tok,prob=prob,valid=accept,legal=legal)

def verify_trace(ledger,x,rng,n):
    u=uniforms(rng,n*2)
    seq=x['tok'];pr=x['prob'];ok=x['valid'];legal=x['legal']
    assert seq.shape==(n*2,11) and pr.shape==legal.shape==ok.shape==(n*2,8,len(VOCAB))
    assert (pr>=0).all() and (pr<=1).all() and np.all((pr>0)==legal)
    assert np.allclose(pr.sum(2),1.,atol=1.e-10,rtol=1.e-12) and not (ok&~legal).any()
    from .semantic import line
    codes=[line(tuple(q)) for q in seq]
    for j,c in enumerate(codes):
        lim=ledger.rank if j<n else ledger.gate(codes[j-n])
        q=ids(c)
        assert lim.accepts(q)
        for z,pos in enumerate(FREE):
            opts=allowed(q[:pos])
            assert legal[j,z].sum()==len(opts) and legal[j,z,list(opts)].all()
            keep=ok[j,z,list(opts)]
            assert np.array_equal(lim.valid(q[:pos]),keep)
            pt=restrict(pr[j,z,list(opts)],keep)
            assert opts[draw(pt,u[j][z])]==q[pos]
    assert not any(ledger.misses(pair) for pair in zip(codes[:n],codes[n:]))
    return (pr*ok).sum(2).reshape(2,n,len(FREE)).transpose(1,0,2).reshape(n,WIDTH)

def model_batch(w,t,seq,learner):
    torch=w.t;dev=w.net.device
    from .semantic import line
    n=len(seq)//2
    prompts=[w.words(t,0,'')]*n+[w.words(t,1,'Partner '+ROLE[0]+' = '+line(tuple(s))+'.') for s in seq[:n]]
    tokens=[p+[w.lex[k] for k in row[:-1]] for p,row in zip(prompts,seq)]
    size=max(map(len,tokens))
    tok=torch.tensor([v+[w.token.eos_token_id]*(size-len(v)) for v in tokens],device=dev)
    pos=torch.tensor([[len(p)-1+j for j in FREE] for p in prompts],device=dev)
    labels=torch.tensor(seq[:,FREE].copy(),dtype=torch.long,device=dev)
    legal=torch.tensor(learner['legal'],dtype=torch.bool,device=dev)
    valid=torch.tensor(learner['valid'],dtype=torch.bool,device=dev)
    # Right padding cannot affect the earlier scored positions of the causal model.
    hidden=w.net.model(input_ids=tok,use_cache=False).last_hidden_state
    logits=torch.nn.functional.linear(hidden[torch.arange(2*n,device=dev)[:,None],pos],w.dictionary).float()/TEMP
    z=torch.softmax(logits.masked_fill(~legal,-torch.inf),dim=-1)
    z=(1.-EPS)*z+EPS*legal.float()/legal.sum(-1,keepdim=True)
    def order(y):
        return y.reshape(2,n,len(FREE)).transpose(0,1).reshape(n,WIDTH)
    mass=order((z*valid.float()).sum(-1))
    point=order(z.gather(2,labels[:,:,None]).squeeze(-1))
    assert torch.isfinite(mass).all() and (mass>0.).all() and (point>0.).all()
    return z,mass,point

def objective_np(mass,point,mode):
    cost=-np.log(np.asarray(mass,dtype=np.float64))
    if mode!='future':return float(cost.mean())
    z=np.log(np.asarray(point,dtype=np.float64)/mass)
    return float((cost+leave_one_out(cost)*z).mean())

def fit(w,t,r,ledger,arm,loc):
    torch=w.t;dev=w.net.device
    assert arm in GROUPS
    learner=list(w.adapt.values())
    opt=torch.optim.AdamW(learner,lr=.0015,weight_decay=0.)
    start=seed(t,r)
    before=adapt_id(w)
    def sample(j,n=BATCH):
        rows=w.generate(t,n,start+j,head=Bound(ledger),show=True)
        assert not any(ledger.misses((rows[i]['code'],rows[i+n]['code'])) for i in range(n))
        return trajectory(rows)
    static=[sample(i) for i in range(STEPS)] if arm=='static' else []
    logs=[];book=[]
    for i in range(STEPS):
        lr=learning_rate(i)
        for g in opt.param_groups:g['lr']=lr
        opt.zero_grad(set_to_none=True)
        obs=static[i] if arm=='static' else sample(i)
        obs['tok']=np.ascontiguousarray(obs['tok'])
        z,mass,point=model_batch(w,t,obs['tok'],obs)
        fee=-mass.log()
        adv=None
        if arm=='future':
            with torch.no_grad():
                seen=fee.cumsum(1)
                future=seen[:,-1:]-seen
                adv=future-(future.sum(0,keepdim=True)-future)/(BATCH-1.)
            loss=(fee+adv*(point.log()-mass.log())).mean()
        else:
            loss=fee.mean()
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(learner,1.,error_if_nonfinite=True)
        opt.step()
        obs.update(mass=mass.detach().cpu().numpy(),point=point.detach().cpu().numpy())
        # Distinguish score/AR numerical differences from stale teacher observations.
        gap=float(np.abs(z.detach().cpu().numpy()-obs['prob']).max())
        stat=path_stats(obs['mass'])
        logs.append(dict(step=i+1,lr=lr,loss=loss.item(),norm=norm.item(),
                         gap=gap,updated=adapt_id(w),**stat))
        book.append(obs)
        del z,mass,point,loss,fee
    opt.zero_grad(set_to_none=True)
    teacher=sample(50,DRAWS)
    mass=(teacher['prob']*teacher['valid']).sum(-1).reshape(2,DRAWS,8).transpose(1,0,2).reshape(DRAWS,WIDTH)
    dump(loc/(arm+'.npz'),**w.snapshot())
    dump(loc/(arm+'_steps.npz'),**{k:np.stack([v[k] for v in book]) for k in book[0]},
         **{'final_'+k:v for k,v in teacher.items()})
    assert logs[-1]['updated']==adapt_id(w) and before!=adapt_id(w)
    return dict(plan=logs,before=before,after=adapt_id(w),terminal=path_stats(mass),
                drawseed=start+50,trainseed=start)

def verify_model(loc,t,r,ledger,arm,rec,initial):
    y=arrays(loc/(arm+'_steps.npz'))
    assert rec['trainseed']==seed(t,r) and rec['drawseed']==seed(t,r)+50
    assert len(rec['plan'])==STEPS and rec['before']==initial
    assert rec['after']==fingerprint(arrays(loc/(arm+'.npz')))==rec['plan'][-1]['updated']
    assert initial!=rec['after']
    for j,log in enumerate(rec['plan']):
        assert log['step']==j+1 and abs(log['lr']-learning_rate(j))<1.e-12 and math.isfinite(log['norm'])
        x={k:v[j] for k,v in y.items() if not k.startswith('final_')}
        verify_trace(ledger,x,seed(t,r)+j,BATCH)
        stats=path_stats(x['mass'])
        assert all(abs(a-log[k])<1.e-8 for k,a in stats.items())
        assert np.isclose(objective_np(x['mass'],x['point'],arm),log['loss'],rtol=1.e-5,atol=3.e-6)
    last={k[6:]:v for k,v in y.items() if k.startswith('final_')}
    stats=path_stats(verify_trace(ledger,last,seed(t,r)+50,DRAWS))
    assert all(abs(a-rec['terminal'][k])<1.e-9 for k,a in stats.items())

def inspect(ledger,rows):
    misses=[ledger.misses(x) for x in pack(rows)]
    stop=[first(ledger,rows[i],rows[DRAWS+i])[0] for i in range(DRAWS)]
    assert all(not m or a<WIDTH for m,a in zip(misses,stop))
    return misses,stop
def run(source,base,out,tasks,model=None,ref=None,begin=0,end=cfg.REPS):
    check(out,'rollout_'+('verify' if ref else 'train'),model)
    w=load_writer(model) if model else None
    if w is not None:
        from .silicon import ready
        from .meter import Sensor
        meter=Sensor()
    try:
        for t in tasks:
            for r in range(begin,end):
                loc=cfg.folders(ref or out,t,r)/'proposal'
                if not ref and is_complete(loc):continue
                start=time.perf_counter()
                _,anchor,led,h,initial=inputs(source,base/'composition',t,r)
                ds=cfg.folders(base/'distillation',t,r)/'proposal'
                assert is_complete(ds)
                prior=read(ds/'draw.json.gz')
                assert prior['teacher']==h and prior['anchor']==list(anchor)
                sig=sha(ds/'draw.json.gz')
                hold=seed(t,r,True)
                if ref:
                    assert is_complete(loc)
                    log=read(loc/'draw.json.gz')
                    assert log['teacher']==h and log['ds_origin']==sig and log['draw_seed']==hold
                    assert log['anchor']==list(anchor) and log['n']==len(led.win)
                    assert set(log['arms'])==set(ARMS)
                    for k in GROUPS:
                        verify_model(loc,t,r,led,k,log['trained'][k],initial)
                    for k,arm in log['arms'].items():
                        rows=arm['rows']
                        assert len(rows)==2*DRAWS
                        audit_rows(rows,hold,DRAWS)
                        assert inspect(led,rows)==(arm['miss'],arm['stop'])
                        assert arm['show']==(k in PLAIN)
                        if k in GROUPS or k.startswith('head_'):
                            assert arm['state']==log['trained'][k.split('_')[-1]]['after']
                        if k in ('copy','joint'):
                            assert arm['state']==prior['arms'][k]['train']['after']
                        if k in ('initial','head'):assert arm['state']==initial
                    print('CHECK',t,r,flush=True)
                    continue
                ready(meter)
                log=dict(task=t,repeat=r,utc=utc(),anchor=anchor,draw_seed=hold,teacher=h,ds_origin=sig,
                         n=len(led.win),setup=time.perf_counter()-start,trained={},arms={})
                with telemetry(loc/'power.json'):
                    for k in GROUPS:
                        ready(meter)
                        t0=time.perf_counter()
                        configure(w,source,r,(t,'online',None,'mask'))
                        assert adapt_id(w)==initial
                        log['trained'][k]=fit(w,t,r,led,k,loc)
                        log['trained'][k]['elapsed']=time.perf_counter()-t0
                        print('STEP',t,r,k,round(time.perf_counter()-t0,2),flush=True)
                    for k in ARMS:
                        head=k=='head' or k.startswith('head_')
                        frozen=k in ('frozen','base_plain')
                        guide,info=configure(w,source,r,(t,'base' if frozen else 'online','online' if head else None,'both' if head else 'mask'))
                        name=k.split('_')[-1]
                        if name in GROUPS:w.restore(arrays(loc/(name+'.npz')))
                        elif k in ('joint','copy'):w.restore(arrays(ds/(k+'.npz')))
                        before=adapt_id(w)
                        show=k in PLAIN
                        tick=time.perf_counter()
                        rows=w.generate(t,DRAWS,hold,head=guide,show=show)
                        elapsed=time.perf_counter()-tick
                        miss,stop=inspect(led,rows)
                        log['arms'][k]=dict(show=show,rows=rows,state=before,head=info['head_file'],elapsed=elapsed,
                                          miss=miss,stop=stop)
                write(loc/'draw.json.gz',log);done(loc)
                print('FINISHED',t,r,round(time.perf_counter()-start,2),flush=True)
    finally:
        if w is not None:meter.close()

def results(base,t):
    z=report(base,t,modes=ARMS,vs=VS)
    logs=[read(cfg.folders(base,t,r)/'proposal'/'draw.json.gz') for r in range(cfg.REPS)]
    obs={};delta={}
    for k in ARMS:
        shots=[s['arms'][k] for s in logs]
        stop=np.asarray([v['stop'] for v in shots])
        miss=np.asarray([v['miss'] for v in shots])
        obs[k]=np.stack([100.*(miss==0).mean(1),100.*(stop==WIDTH).mean(1),
                     100.*(1.-miss.mean(1)/np.asarray([s['n'] for s in logs]))],1)
        z['metrics'][k].update(retain=mean_ci(obs[k][:,0]),through=mean_ci(obs[k][:,1]),
                              choice=mean_ci(obs[k][:,2]))
        if k in GROUPS:
            rec=[q['trained'][k] for q in logs]
            z['metrics'][k].update(terminal={key:mean_ci([q['terminal'][key] for q in rec]) for key in rec[0]['terminal']},
                        mean_s=float(np.mean([q['elapsed'] for q in rec])),
                        max_gap=max(v['gap'] for q in rec for v in q['plan']),
                        mean_bound=np.mean([[s['bound'] for s in q['plan']] for q in rec],axis=0).tolist())
    for a,b in VS:
        if a in obs and b in obs:
            delta[a+'_vs_'+b]=dict(zip(('retain','through','choice'),[mean_ci(x) for x in (obs[a]-obs[b]).T]))
    z['change_pp']=delta
    return z

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('train','check','test','report','verify'))
    p.add_argument('--source',type=Path,default=cfg.ARCHIVE)
    p.add_argument('--base',type=Path,default=LOCATION)
    p.add_argument('--reference',type=Path,default=LOCATION/'rollout')
    p.add_argument('--out',type=Path,default=Path('replay/rollout'))
    p.add_argument('--model',type=Path)
    p.add_argument('--workers',type=int,default=6)
    p.add_argument('--tasks',nargs='+',choices=cfg.TASKS,default=cfg.TASKS)
    p.add_argument('--start',type=int,default=0)
    p.add_argument('--end',type=int,default=cfg.REPS)
    a=p.parse_args()
    if not __debug__ or a.workers<1 or not 0<=a.start<a.end<=cfg.REPS:p.error('Check assertions, workers and repeats')
    if a.phase=='train' and not a.model:p.error('A local Qwen directory is required')
    ref=a.reference if a.phase in ('verify','check') else None
    if ref and a.out.resolve()==ref.resolve():p.error('Choose a separate output')
    if ref or a.phase=='train':run(a.source,a.base,a.out,a.tasks,a.model if not ref else None,ref,a.start,a.end)
    if a.phase in ('test','verify'):test(a.out,a.tasks,a.workers,ref,ARMS,fresh,'rollout')
    if a.phase in ('report','verify'):
        v={t:results(ref or a.out,t) for t in a.tasks}
        write(a.out/'results.json',v)
        write_csv(a.out/'effects.csv',[dict(task=t,comparison=k,**fields(s)) for t,q in v.items() for k,s in q['contrast'].items()])
        if ref:
            from .replay import identical
            gold=read(ref/'results.json')
            identical(v,{k:gold[k] for k in v})
        print('PASS matched rollout',a.tasks)
if __name__=='__main__':main()
