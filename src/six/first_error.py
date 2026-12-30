"""Protocol 16: test sequential feasibility and held state-level outcomes.
All model samples are read-only. Each held action set is collected with the old policy.
"""
import os
if __name__=='__main__':
    for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[k]='1'
from pathlib import Path
import argparse
import numpy as np
from numba import njit
from . import splits as cfg
from .experiment import check,is_complete,done
from .io import read,write,dump,arrays,sha
from .bench import domain
from .semantic import ids,FREE,allowed
from .lang import LIM,compile_pair,score
from .composition import DRAWS,Ledger
from .rewrite import pack,MODES as HR
from .distill import MODES as DS
from .stats import mean_ci,write_csv
from .evaluation import compare_payload

PARTS=('main','stress')
HISTORY='composition'
DISTILL='distillation'
LABELS=list(HR)+['ds_'+k for k in DS]
STEPS=len(FREE)*2
MEASURES=('rank','gate','both','conflict','double','common','common_conflict')
ARCH=cfg.ROOT/'study6'

def incoming(t):
    a=63000+cfg.TASKS.index(t)*200
    return range(a,a+8)

def programs(base,t,r):
    names=[cfg.folders(base/k,t,r)/'proposal' for k in (HISTORY,DISTILL)]
    assert all(is_complete(f) for f in names)
    paths=[f/'draw.json.gz' for f in names]
    a,b=map(read,paths)
    assert b['anchor']==a['anchor'] and sha(paths[0])==b['teacher']
    pool={k:v['rows'] for k,v in a['arms'].items()}
    pool.update({'ds_'+k:v['rows'] for k,v in b['arms'].items()})
    assert set(pool)==set(LABELS)
    return tuple(a['anchor']),pool,b,arrays(names[0]/'probes.npz')

def first(ledger,rank,gate):
    """First disallowed free token (0..15); 16 means the sufficient check passed."""
    loss=np.zeros(STEPS)
    for m,row in enumerate((rank,gate)):
        seq=ids(row['code'])
        condition=ledger.rank if m==0 else ledger.gate(rank['code'])
        for j,p in enumerate(FREE):
            pos=m*len(FREE)+j
            pr=np.asarray(row['p'][j])
            q=seq[:p]
            mask=condition.valid(q)
            assert len(pr)==len(mask) and abs(pr.sum()-1.)<2.e-5
            loss[pos]=pr[~mask].sum()
            if not mask[allowed(q).index(seq[p])]:
                return pos,loss
    return STEPS,loss

def exposure(anchor,pool,b,train):
    led=Ledger(train,anchor)
    at=[];mass=[];fail=[]
    for m in DS:
        rows=pool['ds_'+m]
        pos,probs=zip(*(first(led,rows[d],rows[d+DRAWS]) for d in range(DRAWS)))
        missed=np.array([led.misses(q) for q in pack(rows)])
        assert missed.tolist()==b['arms'][m]['miss']
        # A change in both cannot restore a rejected second stage if rank passed.
        assert np.all((np.array(pos)<8)|((np.array(pos)==STEPS)==(missed==0)))
        at.append(pos);mass.append(probs);fail.append(missed)
    return dict(at=np.asarray(at,dtype=np.int32),mass=np.asarray(mass),lost=np.asarray(fail,dtype=np.int32),n=np.array(len(led.win)))

@njit(cache=True)
def signal(codes,values):
    n=len(codes);m=len(values)
    out=np.empty((n,m),np.float64)
    stack=np.empty(LIM)
    for i in range(n):
        for k in range(m):out[i,k]=score(codes[i],values[k],stack)
    return out

@njit(cache=True)
def pick(scores,default,cut,ix,jx):
    out=np.empty((len(ix),len(cut)-1),np.int32)
    for d in range(len(ix)):
        for q in range(len(cut)-1):
            best=-1.e100;win=-1
            for k in range(cut[q],cut[q+1]):
                if default[k] or scores[jx[d],k]>0.:
                    v=scores[ix[d],k]
                    if v>best:
                        best=v;win=k
            assert win>=cut[q]
            out[d,q]=win
    return out

def panel(t,r,anchor):
    d=domain(t)
    seed=7100000+cfg.TASKS.index(t)*1000+r
    rng=np.random.default_rng(seed)
    options=[];origin=[];nseen=[]
    for k,scene in enumerate(d.SCENES):
        for s in incoming(t):
            tape=np.empty((24000,10))
            *_,info=d.policy_run(scene,s,anchor,tape=tape)
            log=tape[:info[10]]
            if not len(log):
                nseen.append(0)
                continue
            bounds=np.r_[0,1+np.flatnonzero(np.diff(log[:,8])),len(log)]
            n=len(bounds)-1
            nseen.append(n)
            for j in np.sort(rng.choice(n,min(n,24),replace=False)):
                rows=log[bounds[j]:bounds[j+1]]
                origin.append((k,s,int(rows[0,8])))
                if t=='gpu':
                    rows=np.r_[np.zeros((1,10)),rows]
                    rows[0,9]=1.
                elif t=='pack':
                    # The old policy gives exact ties to Best Fit, then recorded order.
                    i=np.flatnonzero(rows[:,9])[0]
                    rows=np.r_[rows[i:i+1],rows[:i],rows[i+1:]]
                assert rows[:,9].sum()==1
                options.append(rows[:,[0,1,2,3,4,5,6,7,9]])
    assert options
    a=np.concatenate(options)
    return dict(values=a[:,:8].copy(),default=a[:,8].astype(bool),cuts=np.r_[0,np.cumsum([len(q) for q in options])].astype(np.int64),
                origin=np.array(origin,dtype=np.int64),opportunities=np.array(nseen,dtype=np.int64))

def decision_states(obs,anchor,pool):
    """The candidate set, feature values and tie order are held fixed in all substitutions."""
    code=list(dict.fromkeys([*anchor]+[v['code'] for tag in LABELS for v in pool[tag]]))
    lookup={v:i for i,v in enumerate(code)}
    compiled=np.stack([compile_pair((c,c))[0] for c in code])
    sc=signal(compiled,obs['values'])
    def choose(items):
        ii,jj=np.array([[lookup[u],lookup[v]] for u,v in items],dtype=np.int32).T
        return pick(sc,obs['default'],obs['cuts'],ii,jj)
    win=choose([anchor])[0]
    flags=[]
    for tag in LABELS:
        q=pack(pool[tag])
        results=[choose([(u,anchor[1]) for u,v in q]),choose([(anchor[0],v) for u,v in q]),choose(q)]
        flags.append(np.array(results)!=win[None,None,:])
    flags=np.stack(flags)
    rank,gate,both=[flags[:,j] for j in range(3)]
    safe=(~rank)&(~gate)
    conflict=safe&both
    union=safe[LABELS.index('joint')]&safe[LABELS.index('independent')]
    shared=np.broadcast_to(union,safe.shape)
    assert np.array_equal(rank[LABELS.index('joint')],rank[LABELS.index('independent')])
    allvals=np.stack([rank,gate,both,conflict,safe,shared,shared&both],-1)
    main=obs['origin'][:,0]<4
    assert main.any() and (~main).any()
    reads=np.array([allvals[:,:,use,:].sum(axis=2) for use in (main,~main)])
    return dict(winner=win,counts=reads,nobs=np.array([main.sum(),(~main).sum()]),
                masks=np.packbits(flags,axis=-1,bitorder='little'))

def compute(base,t,r):
    anchor,pool,ref,old=programs(base,t,r)
    z=exposure(anchor,pool,ref,old)
    sample=panel(t,r,anchor)
    obs=decision_states(sample,anchor,pool)
    return {**z,**sample,**obs}

def summary(records):
    at=np.stack([s['at'] for s in records])
    mass=np.stack([s['mass'] for s in records])
    lost=np.stack([s['lost'] for s in records])
    den=np.array([int(s['n']) for s in records])
    nobs=np.stack([s['nobs'] for s in records])
    counts=np.stack([s['counts'] for s in records])
    out={}
    for u,tag in enumerate(DS):
        a=at[:,u]
        indices=np.arange(STEPS)
        risk=(a[...,None]>=indices).sum(axis=(0,1))
        event=(a[...,None]==indices).sum(axis=(0,1))
        predicted=mass[:,u].sum(axis=(0,1))
        rate=np.divide(event,risk,out=np.zeros(STEPS),where=risk>0)
        expected=np.divide(predicted,risk,out=np.zeros(STEPS),where=risk>0)
        kept=(a==STEPS).mean()
        assert abs(np.prod(1.-rate)-kept)<1.e-12 and int(event.sum()+(a==STEPS).sum())==a.size
        stayed=lost[:,u]==0
        out[tag]=dict(total=a.size,at_risk=risk.tolist(),first=event.tolist(),mean_invalid=expected.tolist(),
            conditional=rate.tolist(),rank=int((a<8).sum()),gate=int(((a>=8)&(a<16)).sum()),
            retained=int((a==16).sum()),rescued=int(((a<8)&stayed).sum()),same=int(stayed.sum()),
            lost=mean_ci((lost[:,u].mean(1)/den)*100.),sequence_failure=mean_ci((~stayed).mean(1)*100.))
    held={}
    def by_group(x,d):
        assert np.all(d>0)
        return mean_ci(100*x/d)
    for j,k in enumerate(PARTS):
        scores=counts[:,j].sum(2) # repeat x arm x metric
        trials=nobs[:,j]*DRAWS
        def metric(tag):
            a=scores[:,LABELS.index(tag)]
            return {col:by_group(a[:,i],trials) for i,col in enumerate(MEASURES)}|dict(
                conditional=by_group(a[:,3],a[:,4]),common_rate=by_group(a[:,6],a[:,5]),
                counts=dict(zip(MEASURES,a.sum(0).tolist())))
        jj=scores[:,LABELS.index('joint')]
        ii=scores[:,LABELS.index('independent')]
        assert np.array_equal(jj[:,5],ii[:,5])
        q=dict(states=int(nobs[:,j].sum()),comparisons=int(trials.sum()),methods={tag:metric(tag) for tag in LABELS})
        for name,num in (('novel',3),('changed',2),('common',6)):
            denom=ii[:,5] if name=='common' else trials
            q[name+'_reduction_pp']=by_group(ii[:,num]-jj[:,num],denom)
        held[k]=q
    return dict(prefix=out,held=held)

def run(base,out,tasks,ref=None):
    check(out,'first_error_'+('verify' if ref else 'analyze'))
    res={}
    for task in tasks:
        obs=[]
        for r in range(cfg.REPS):
            place=cfg.folders(out,task,r)
            if not ref and is_complete(place):
                xs=arrays(place/'states.npz')
            else:
                xs=compute(base,task,r)
                if ref:
                    gold=cfg.folders(ref,task,r)
                    assert is_complete(gold)
                    compare_payload(xs,arrays(gold/'states.npz'))
                dump(place/'states.npz',**xs)
                done(place)
            obs.append({k:xs[k] for k in ('at','lost','mass','n','nobs','counts')})
            print(task,r,xs['nobs'].tolist(),flush=True)
        res[task]=summary(obs)
    if ref:
        from .replay import identical
        gold=read(ref/'results.json')
        identical(res,{k:gold[k] for k in tasks})
    write(out/'results.json',res)
    write_csv(out/'events.csv',[dict(task=t,phase=k,method=m,states=z['states'],comparison=z['comparisons'],
          joint_rate=q['both'][0],conflicts=q['conflict'][0],n_conflicts=q['counts']['conflict'],
          common_rate=q['common_rate'][0],single_rank=q['rank'][0],single_gate=q['gate'][0])
          for t,v in res.items() for k,z in v['held'].items() for m,q in z['methods'].items()])
    print('PASS held states',tasks,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('analyze','verify'))
    parser.add_argument('--base',type=Path,default=ARCH)
    parser.add_argument('--out',type=Path,default=Path('replay/first_error'))
    parser.add_argument('--reference',type=Path,default=ARCH/'first_error')
    parser.add_argument('--tasks',nargs='+',choices=cfg.TASKS,default=cfg.TASKS)
    p=parser.parse_args()
    if not __debug__:parser.error('Keep assertions on')
    if p.mode=='verify' and p.out.resolve()==p.reference.resolve():parser.error('Use separate output')
    run(p.base,p.out,p.tasks,p.reference if p.mode=='verify' else None)
