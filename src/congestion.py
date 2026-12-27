"""Separate follow-up. Learn from repeated failures on the states reached by our own policy."""
from collections import deque
from functools import lru_cache
from statistics import mean
import math
import numpy as np
from .credit import (ARMS, REPS, INIT, BASE, ROOT, Judge, Estimator, SCENES, SPLITS, REFERENCE,
                     load, dump, canon, idof, save_csv, compile_line, checked_adapter)
from .sim import simulate,arrivals
from .programs import make_router
from .experiment import feasible
from .benchmark import paired

TRAIN=range(900,908)
CONFIRM=range(1000,1040)
SPLITS.update(confirm3=CONFIRM)
MODEL=Estimator(REFERENCE)
def windows(times,late):
    t=np.array(times)
    ends=np.searchsorted(t,t+2000,side='left')
    count=np.r_[0,np.cumsum(late)]
    return (count[ends]-count[:-1])>=2

def estimate(X,y):
    # Convex penalized logistic regression, damped Newton method.
    mu=X.mean(0);sd=X.std(0);sd[sd<1e-8]=1.
    X=np.column_stack((np.ones(len(X)),(X-mu)/sd))
    beta=np.zeros(X.shape[1])
    penalty=np.full_like(beta,10.)
    penalty[0]=0.
    def value(b):
        z=X@b
        return np.sum(np.logaddexp(z,0.)-y*z)+.5*(b*penalty)@b
    for _ in range(40):
        p=1/(1+np.exp(-np.clip(X@beta,-50,50)))
        grad=X.T@(p-y)+penalty*beta
        if np.max(abs(grad))<1e-6:break
        d=np.linalg.solve((X.T*(p*(1-p)))@X+np.diag(penalty),grad)
        a=1.
        while a>1e-6 and value(beta-a*d)>value(beta)-.0001*a*(grad@d):a*=.5
        beta-=a*d
    slopes=beta[1:]/sd
    return np.r_[beta[0]-mu@slopes,slopes].round(8).tolist()

def blocks(p,states=None):
    base=make_router(MODEL,INIT)
    histories=[deque(),deque()]
    expr=[compile_line(line,'guard') for line in p['library']]
    w=p['w']
    last=-math.inf
    def act(cards,t,L,g,i,thr):
        nonlocal last
        for h,ms in zip(histories,(1000.,5000.)):
            while h and h[0]<=t-ms:h.popleft()
            h.append(t)
        lo=[c.load for c in cards]
        top,bottom=max(lo),min(lo)
        v=(sum(lo)/64,top/16,bottom/16,sum(len(c.queue) for c in cards)/16,
           len(histories[0])/20,len(histories[1])/100,(top-bottom)/16)
        row=v+tuple(f(v) for f in expr)
        if states is not None:states.append(row)
        score=w[0]+sum(b*x for b,x in zip(w[1:],row)) if w else -math.inf
        if 'ceiling' in p:
            if score>p['ceiling']:last=t
            alert=t<5000 or t-last<5000
        else:alert=score>=0
        if alert:
            act.count+=1
            return lo.index(bottom)
        return base(cards,t,L,g,i,thr)
    act.count=0
    return act

@lru_cache(None)
def reference_delay(sc,s):
    m={};simulate(BASE,sc,s,arrival_delay=m)
    return np.array([m[i] for i in range(len(m))])

def library(kind,r,source):
    if kind=='plain':return []
    chosen=[]
    for t in range(1,6):
        record=load(source/'rounds'/f'{kind}_{r}_{t}.json')
        for z in record['parsed']['guard'][1:]:
            if 'line' in z and z['line'] not in chosen:chosen.append(z['line'])
    return chosen

def train(task):
    arm,r,source=task
    p=dict(library=library(arm,r,source),w=[])
    cap={};xs=[];ys=[];trace=[];models=[]
    for step in range(1,4):
        for sc in SCENES[:4]:
            for s in TRAIN:
                labels={};rows=[]
                fn=blocks(p,rows)
                res=simulate(BASE,sc,s,router=fn,arrival_delay=labels)
                delta=np.array([labels[i] for i in range(len(rows))])-reference_delay(sc,s)
                seen=windows([i[0] for i in arrivals(sc,s)],delta>50.)
                old=cap.get((sc,s),np.zeros_like(seen))
                cap[sc,s]=old|seen
                trace.append(dict(method=arm,rep=r,step=step,scene=sc,seed=s,policy=idof(p),
                                  n=len(rows),late=int((delta>50).sum()),positive=int(seen.sum()),
                                  added=int((seen&~old).sum()),total=int((old|seen).sum()),
                                  alarms=fn.count,energy=res['e'],tt=res['tt']))
                xs.append(np.array(rows));ys.append(old|seen)
        X=np.vstack(xs);y=np.concatenate(ys)
        p=dict(library=p['library'],w=estimate(X,y))
        models.append(dict(step=step,policy=p,version=idof(p),samples=len(y),positive=int(y.sum())))
    return dict(method=arm,rep=r,models=models),trace

def build(pool,out,source):
    tasks=[('plain',0,source)]+[(a,r,source) for a in ARMS for r in range(REPS)]
    trained,trace=zip(*pool.map(train,tasks))
    dump(out/'frozen.json',trained)
    save_csv(out/'training.csv',[z for x in trace for z in x])
    print('All ten fits frozen before confirmation',flush=True)

class Confirm(Judge):
    def run(self,p,scene,seed,audit=None):
        if 'library' in p:
            fn=blocks(p)
            z=simulate(BASE,scene,seed,router=fn,audit=audit)
            z['alarms']=fn.count
            return z
        return super().run(p,scene,seed,audit)

def evaluate(job):
    p,seeds=job
    SPLITS['confirm3']=seeds
    j=Confirm(MODEL)
    main=j.assess(p,'confirm3')
    shift=j.assess(p,'confirm3',['shift'])
    flash=j.assess(p,'confirm3',['flash'])
    res=[]
    for sc in SCENES+['flash']:
        for s in seeds:
            x=j.trace(p,sc,s);y=j.trace(BASE,sc,s)
            diff=dict(dv=100*max(a-b for a,b in zip(x['risk'],y['risk'])),dt=x['tt']-y['tt'],
                      complete=x['n']==x['completed'])
            res.append(dict(scene=sc,seed=s,n=x['n'],alarms=x.get('alarms',0),e=x['e'],tt=x['tt'],
                            **{'risk'+str(i+1):v*100 for i,v in enumerate(x['risk'])},**diff,ok=feasible(diff)))
    return idof(p),(dict(main=main,shift=shift,flash=flash),res)

def calibrate(src,out):
    models=load(src/'frozen.json')
    def score_limit(p):
        w=p['w']
        scores=[]
        for s in TRAIN:
            rows=[]
            fn=blocks(dict(library=p['library'],w=[]),rows)
            simulate(BASE,'low',s,router=fn)
            for z,(t,L,g) in zip(rows,arrivals('low',s)):
                if t>=5000:scores.append(w[0]+sum(b*x for b,x in zip(w[1:],z)))
        return dict(p,ceiling=float(np.percentile(scores,95)),count=len(scores))
    policies={'rate':[score_limit(dict(library=[],w=[0.,0.,0.,0.,0.,0.,100.,0.]))]}
    for arm in ('plain',)+ARMS:
        for step in (1,3):
            policies['cal_'+arm+str(step)]=[score_limit(x['models'][step-1]['policy']) for x in models if x['method']==arm]
    dump(out/'thresholds.json',policies)

def confirm(pool,src,out,calibrated=False):
    seeds=range(1200,1260) if calibrated else CONFIRM
    trained=load(src/'frozen.json')
    prev=load(REFERENCE/'results'/'versions.json')
    versions={a:prev[a] for a in ('base','anchor','old_rsi','feedback','quadratic')}
    versions.update(load(REFERENCE/'repair'/'frozen.json'))
    for arm in ('plain',)+ARMS:
        for step in (1,3):
            versions[arm+str(step)]=[x['models'][step-1]['policy'] for x in trained if x['method']==arm]
    if calibrated:versions.update(load(out/'thresholds.json'))
    unique={idof(p):p for ps in versions.values() for p in ps}
    if len({canon(p) for ps in versions.values() for p in ps})!=len(unique):raise ValueError('hash collision')
    print('Evaluating',len(unique),'unique policies',flush=True)
    table=dict(pool.map(evaluate,[(p,seeds) for p in unique.values()]))
    stats={};rows=[];detail=[]
    for arm,ps in versions.items():
        per=[];values={s:[] for s in seeds}
        for r,p in enumerate(ps):
            m,obs=table[idof(p)]
            head=dict(method=arm,rep=r,version=idof(p))
            detail.append(dict(**head,**m))
            rows.extend(dict(**head,**v) for v in obs)
            f=[v for v in obs if v['scene'] in SCENES[:4]]
            for z in f:values[z['seed']].append(z['e'])
            per.append(dict(**head,**{k:m['main'][k] for k in ('e','dv','dt','ok')},
                        bad=sum(not v['ok'] for v in f),shift=m['shift']['ok'],flash=m['flash']['ok'],
                        rate=100*sum(v['alarms'] for v in f)/sum(v['n'] for v in f)))
        per_seed=[mean(v) for v in values.values()]
        stats[arm]=dict(n=len(ps),seeds=per_seed,runs=per,e=mean(per_seed),rate=mean(v['rate'] for v in per),
                        **{k:sum(v[k] for v in per) for k in ('bad','ok','shift','flash')},
                        **{k:max(v[k] for v in per) for k in ('dv','dt')})
        print(arm,round(mean(per_seed),3),stats[arm]['ok'],'of',len(ps),flush=True)
    for x in stats.values():x['vs']={k:paired(v['seeds'],x['seeds']) for k,v in stats.items()}
    dump(out/'summary.json',stats)
    dump(out/'cases.json',detail)
    save_csv(out/'test.csv',rows)
