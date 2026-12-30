"""Prefix feasibility for conditional program rewrites. No environment at decode time.
This module is independent of the Qwen implementation. See protocol 10.
"""
from collections import OrderedDict
import numpy as np
from numba import njit
from .semantic import TRIPLES,CMP,TRI_INDEX,SUFFIX,TEST_INDEX,evaluate_arms,allowed,ids,FREE,line,uniforms,draw,FIXED
from . import splits as cfg
from .lang import score,compile_pair,LIM

DRAWS=64

def rngids(task,r):
    offset=cfg.TASKS.index(task)*1000+r
    return 4780000+offset,4910000+offset

def collect(task,r,anchor):
    # Each row has eight features, a timestamp ordinal and a default indicator.
    # GPU uses a virtual score-zero default with priority on equality.
    from .bench import domain
    d=domain(task)
    rng=np.random.default_rng(rngids(task,r)[0])
    data=[];origin=[];elapsed=[]
    prog=compile_pair(anchor)
    for group in cfg.ranges(task,r):
        for sc in d.SCENES[:4]:
            log=np.empty((24000,10))
            *_,summary=d.policy_run(sc,group[0],anchor,tape=log)
            tape=log[:summary[10]]
            if not len(tape):
                elapsed.append(0)
                continue
            bounds=np.r_[0,1+np.flatnonzero(np.diff(tape[:,8])),len(tape)]
            chosen=np.sort(rng.choice(len(bounds)-1,min(24,len(bounds)-1),replace=False))
            elapsed.append(len(chosen))
            for n in chosen:
                raw=tape[bounds[n]:bounds[n+1]]
                origin.append((cfg.TASKS.index(task),group[0],d.SCENES.index(sc),int(raw[0,8])))
                rows=raw.copy()
                if task=='gpu':
                    assert not rows[:,9].any()
                    rows=np.r_[np.zeros((1,10)),rows];rows[0,9]=1.
                assert np.sum(rows[:,9])==1
                if task=='pack':
                    # The simulator prefers best fit on every exact score tie.
                    ix=np.nonzero(rows[:,9])[0][0]
                    rows=np.r_[rows[ix:ix+1],rows[:ix],rows[ix+1:]]
                data.append(rows[:,[0,1,2,3,4,5,6,7,9]])
    assert data
    x=np.concatenate(data)
    cuts=np.r_[0,np.cumsum(list(map(len,data)))].astype(np.int64)
    st=np.empty(LIM,dtype=np.float64)
    winner=[]
    for lo,hi in zip(cuts,cuts[1:]):
        result=[]
        for row in x[lo:hi]:
            eligible=row[8] or score(prog[1],row[:8],st)>0
            result.append(score(prog[0],row[:8],st) if eligible else -np.inf)
        winner.append(int(lo)+int(np.argmax(result)))
    return dict(values=x[:,:8].copy(),default=x[:,8].astype(bool),cuts=cuts,
        winner=np.array(winner,dtype=np.int64),origin=np.array(origin,dtype=np.int64),used=np.array(elapsed))

@njit(cache=True)
def rankset(val,guard,greater,other,strict):
    # Every comparison is a product of the chosen branch on two operands.
    # Reduce same-branch constraints to masks before testing mixed comparisons.
    m=len(val);n=len(guard)
    feasible=np.zeros((m,n,m),np.bool_)
    for k in range(n):
        left=np.ones(m,np.bool_);right=np.ones(m,np.bool_)
        mix=np.empty(len(greater),np.int64);size=0
        count=0
        for j in range(len(greater)):
            a,b=greater[j],other[j]
            if guard[k,a]!=guard[k,b]:
                mix[size]=j;size+=1
            else:
                filt=left if guard[k,a] else right
                if strict[j]:
                    for u in range(m):
                        if val[u,a]<=val[u,b]:filt[u]=False
                else:
                    for u in range(m):
                        if val[u,a]<val[u,b]:filt[u]=False
        for u in range(m):
            if not left[u]:continue
            for v in range(m):
                if not right[v]:continue
                ok=True
                for i in range(size):
                    j=mix[i]
                    a=greater[j];b=other[j]
                    l=val[u if guard[k,a] else v,a]
                    z=val[u if guard[k,b] else v,b]
                    if l<z or l==z and strict[j]:
                        ok=False;break
                feasible[u,k,v]=ok
    return feasible

@njit(cache=True)
def gateset(pos,guard,ix,want):
    # For a fixed predicate, the two branches of a gate never depend on
    # each other. Keep only branches satisfying labels on their own side.
    m=len(pos);n=len(guard)
    valid=np.zeros((2,m,n),np.bool_)
    for k in range(n):
        for side in range(2):
            idx=np.empty(len(ix),np.int64);nq=0
            for i in ix:
                if guard[k,i]==(side==0):
                    idx[nq]=i;nq+=1
            for u in range(m):
                ok=True
                for j in range(nq):
                    a=idx[j]
                    if pos[u,a]!=want[a]:
                        ok=False;break
                valid[side,u,k]=ok
    return valid

CMP_INDEX={p:i for i,p in enumerate(CMP)}
class Prefix:
    def __init__(self,rank=None,mask=None):
        if rank is not None:
            self.rank=rank
            self.mask=None
            self.pre=rank.any(2)
            self.count=int(rank.sum())
        else:
            self.rank=None
            self.mask=mask
            self.pre=mask[0]&mask[1].any(0)[None,:]
            self.count=int((mask[0].sum(0)*mask[1].sum(0)).sum())
        self.first=self.pre.any(1)
        if self.count==0:raise AssertionError('No feasible program')
    def accepts(self,t):
        if len(t)<=3:return self.first[SUFFIX[t]].any()
        i=TRI_INDEX[t[:3]]
        if len(t)<=7:return self.pre[i,TEST_INDEX[t[4:7]]].any()
        j=CMP_INDEX[t[4:7]]
        return self.pre[i,j] and (
            self.rank[i,j,SUFFIX[t[8:]]].any() if self.mask is None
            else self.mask[1,SUFFIX[t[8:]],j].any())
    def valid(self,prefix):
        p=tuple(prefix)
        ok=np.array([self.accepts(p+(v,)) for v in allowed(p)],dtype=bool)
        if not ok.any():raise AssertionError(('Dead prefix',p))
        return ok

class Ledger:
    def __init__(self,data,anchor):
        self.data=data
        self.base=tuple(anchor)
        self.val,self.guard=evaluate_arms(data['values'].T)
        self.val=np.ascontiguousarray(self.val)
        self.pos=np.ascontiguousarray(self.val>0)
        self.guard=np.ascontiguousarray(self.guard)
        self.dflt=data['default'];self.win=data['winner'];self.cuts=data['cuts']
        self.target=np.repeat(self.win,np.diff(self.cuts))
        self.index=np.arange(len(self.target))
        self.cache=OrderedDict()
        self.retained=(self.compute(anchor[1])>0)|self.dflt
        challengers=self.retained&(self.target!=self.index)
        v=self.index[challengers];u=self.target[challengers]
        self.rank=Prefix(rank=rankset(self.val,self.guard,u,v,u>v))
        self.independent=self.gate(anchor[0])
        assert self.rank.accepts(ids(anchor[0]))
        assert self.independent.accepts(ids(anchor[1]))
        assert not self.misses(anchor)
    def compute(self,src):
        q=ids(src)
        v=self.val[TRI_INDEX[q[:3]]]
        u=self.val[TRI_INDEX[q[8:]]]
        return np.where(self.guard[CMP_INDEX[q[4:7]]],v,u)
    def danger(self,rank):
        v=self.compute(rank)
        return (v>v[self.target])|((v==v[self.target])&(self.index<self.target))
    def gate(self,rank):
        if rank not in self.cache:
            veto=self.danger(rank)
            # Independence is tested by holding the OLD ranking fixed.
            assert not (self.retained&veto).any()
            yes=self.index==self.target
            use=np.flatnonzero(~self.dflt&(yes|veto))
            self.cache[rank]=Prefix(mask=gateset(self.pos,self.guard,use,yes))
            assert self.cache[rank].accepts(ids(self.base[1]))
            if len(self.cache)>220:self.cache.popitem(last=False)
        return self.cache[rank]
    def misses(self,program):
        allowed=(self.compute(program[1])>0)|self.dflt
        challenged=np.logical_or.reduceat(allowed&self.danger(program[0]),self.cuts[:-1])
        return int(np.sum(challenged|~allowed[self.win]))

def restrict(p,ok):
    z=np.where(ok,p,0.)
    if z.sum()<=0:raise AssertionError('No possible completion')
    return z/z.sum()
class Bound:
    """Hook between the archived next-token distribution and the random draw."""
    def __init__(self,ledger,guide=None,independent=False):
        self.ledger=ledger;self.guide=guide;self.independent=independent
    def residual(self,k,g,amp,scale):
        selector=self.ledger.rank if not k else (self.ledger.independent if self.independent else self.ledger.gate(g))
        return selector,self.guide.residual(k,g,amp,scale) if self.guide else None
    def delta(self,k,prefix,h):
        return self.guide.delta(k,prefix,h[1]) if self.guide else np.zeros(len(allowed(prefix)))
    @staticmethod
    def restrict(row,q,p,h):
        opts=h[0]
        ok=opts.valid(q)
        row.setdefault('unconstrained',[]).append(p.tolist())
        row.setdefault('possible',[]).append(ok.astype(int).tolist())
        row['feasible']=opts.count
        return restrict(p,ok)

def construct_flat(ledger,n,seed):
    out=[];rules=Bound(ledger)
    u=uniforms(seed,2*n)
    for k in (0,1):
        for j in range(n):
            partner=out[j]['code'] if k else None
            h=rules.residual(k,partner,0,0)
            row=dict(role=k,partner=partner,p=[])
            q=[]
            for step,b in enumerate(FREE):
                options=allowed(q)
                p=rules.restrict(row,q,np.ones(len(options))/len(options),h)
                row['p'].append(p.tolist())
                q.append(options[draw(p,u[j+n*k][step])])
                if b+1 in FIXED:q.append(FIXED[b+1])
            row['code']=line(q)
            out.append(row)
    return out
