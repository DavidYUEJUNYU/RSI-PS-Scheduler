"""A short conditional Python grammar and a learned compatibility model.

No lookup of an optimal solution. A code vector is its behavior at task-agnostic
probe points. The conditional head is updated by *differences of differences*
of two programs with two other programs. It suggests tokens, not whole-candidate
reranking. An exact uniform-suffix expectation provides a cheap prefix potential.
"""
from functools import lru_cache
from itertools import product
import random
import numpy as np
from .lang import FIELDS,code
OPS=('+','-','*','/')
VOCAB=FIELDS+OPS+('if','>','else')
CHOICES=tuple(range(8));ARITH=tuple(range(8,12))
FREE=(0,1,2,4,6,8,9,10)
FIXED={3:12,5:13,7:14}
PROBES=72
def allowed(seq):
    i=len(seq)
    if i in (1,9):return ARITH
    if i in (2,6,10):return tuple(x for x in CHOICES if x!=seq[i-2])
    if i in FIXED:return (FIXED[i],)
    if i in (0,4,8):return CHOICES
    raise ValueError('grammar exhausted')
def line(seq):
    if len(seq)!=11 or any(k not in allowed(seq[:i]) for i,k in enumerate(seq)):
        raise ValueError('illegal tokens')
    s=' '.join(VOCAB[k] for k in seq)
    code(s)
    return s
def ids(s):
    z=tuple(VOCAB.index(k) for k in s.split())
    assert line(z)==s
    return z
def draw(weights,u):
    for i,p in enumerate(weights):
        u-=p
        if u<0:return i
    return len(weights)-1
def uniforms(seed,n):
    rng=random.Random(seed)
    return [[rng.random() for _ in FREE] for _ in range(n)]
def uniform(seed,n):
    rows=[]
    for u in uniforms(seed,2*n):
        q=[];j=0
        for i in range(11):
            if i in FIXED:q.append(FIXED[i]);continue
            a=allowed(q);q.append(a[int(u[j]*len(a))]);j+=1
        rows.append(line(q))
    return list(zip(rows[:n],rows[n:]))

def audit_rows(rows,seed,n):
    assert len(rows)==2*n
    for i,(r,us) in enumerate(zip(rows,uniforms(seed,2*n))):
        assert r['role']==i//n and len(r['p'])==len(FREE)
        seq=ids(r['code'])
        for j,k in enumerate(FREE):
            opts=allowed(seq[:k]);p=r['p'][j]
            assert len(opts)==len(p) and min(p)>=0 and abs(sum(p)-1)<2e-5
            assert opts[draw(p,us[j])]==seq[k]

def probes():
    x=np.random.default_rng(8441).uniform(.01,.99,(8,PROBES))
    # Include endpoints, ties and some signed gains. Fixed before any target measurement.
    x[:,::3]=(x[:,::3]*4).round()/4.
    x[0,::4]*=-1
    return x

def primitive(v=None,binary=False):
    if v is None:v=probes()
    # Centering is shared. Both sides are legal and have different operands.
    byrole=[{},{}]
    tests={}
    for a,b in product(CHOICES,repeat=2):
        if a==b:continue
        lhs,rhs=v[a],v[b]
        tests[a,13,b]=(lhs>rhs).astype(np.float64)
        for j,s in enumerate((lhs+rhs,lhs-rhs,lhs*rhs,np.divide(lhs,rhs,out=np.zeros(PROBES),where=abs(rhs)>=1e-5))):
            # Bounded monotone score and binary authorization. The dispatcher's
            # physical arithmetic remains unchanged.
            byrole[0][a,8+j,b]=(s>0).astype(np.float64) if binary else np.tanh(s)
            byrole[1][a,8+j,b]=(s>0).astype(np.float64)
    def prefixes(table):
        raw=list(table.items())
        for m in (0,1,2):
            for key in dict.fromkeys(k[:m] for k,_ in raw):
                table[key]=np.mean([z for k,z in raw if k[:m]==key],axis=0)
    for z in byrole+[tests]:prefixes(z)
    return byrole,tests
BRANCH,TEST=primitive()
@lru_cache(40000)
def vector(role,seq):
    # E[phi(code)|prefix] under uniform legal suffixes, including comparisons.
    a=BRANCH[role]
    left=a[seq[:3]]
    right=a[seq[8:]]
    keep=TEST[seq[4:7]]
    return (left*keep+right*(1.-keep)-a[()])/np.sqrt(PROBES)
def features(role,program):
    if program is None:return np.zeros(PROBES)
    return vector(role,ids(program))
@lru_cache(20000)
def children(role,seq):
    return np.stack([vector(role,seq+(x,)) for x in allowed(seq)])
def shift(role,prefix,h):
    seq=tuple(prefix)
    return np.einsum('ij,j->i',children(role,seq)-vector(role,seq),h)

TRIPLES=tuple(k for k in BRANCH[0] if len(k)==3)
CMP=tuple(k for k in TEST if len(k)==3)
TRI_INDEX={k:j for j,k in enumerate(TRIPLES)}
SUFFIX={prefix:np.array([j for j,t in enumerate(TRIPLES) if t[:len(prefix)]==prefix])
        for prefix in dict.fromkeys(t[:k] for k in range(4) for t in TRIPLES)}
TEST_INDEX={prefix:np.array([j for j,t in enumerate(CMP) if t[:len(prefix)]==prefix])
        for prefix in dict.fromkeys(t[:k] for k in range(4) for t in CMP)}

def evaluate_arms(v):
    a,b,c=np.array(TRIPLES).T
    x=v[a];y=v[c]
    u=np.stack((x+y,x-y,x*y,np.divide(x,y,out=np.zeros_like(x),where=np.abs(y)>=1e-5)))
    s=u[b-8,np.arange(len(b))].clip(-1.e6,1.e6)
    i,_,j=np.array(CMP).T
    return s,v[i]>v[j]

class LocalMap:
    """Exact uniform suffix mean of alternative-win and gate indicators on probe pairs."""
    def __init__(self,obs):
        self.obs=np.ascontiguousarray(obs,dtype=np.float64)
        assert self.obs.shape==(16,PROBES)
        self.val,u=evaluate_arms(obs[:8])
        self.ref,v=evaluate_arms(obs[8:])
        # Three partial code regimes: unknown left, unknown comparison, unknown right.
        # The same arithmetic branch is evaluated at both inputs when a comparison agrees.
        self.pattern=np.stack((u&v,~u&~v,u&~v,~u&v)).astype(float)
        self.cond={k:self.pattern[:,j,:].mean(1) for k,j in TEST_INDEX.items()}
        self.pos=(self.val>0).astype(float)
        self.eligible={k:self.pos[j].mean(0) for k,j in SUFFIX.items()}
        win=self.val>self.ref
        vs=self.val[:,None,:]>self.ref[None,:,:]
        # mixed cases average over an unobserved legal right clause
        W=np.stack((win,np.broadcast_to(win.mean(0),win.shape),vs.mean(1),vs.mean(0))).astype(float)
        self.ranking={k:W[:,j].mean(1) for k,j in SUFFIX.items()}
        self.cache={}
        self.origin=(self.raw(0,()),self.raw(1,()))
    def raw(self,role,q):
        cond=self.cond[q[4:7]]
        if role:
            p=cond[0]+cond[2]
            return p*self.eligible[q[:3]]+(1-p)*self.eligible[q[8:]]
        if len(q)<=8:
            return (cond*self.ranking[q[:3]]).sum(0)
        k=TRI_INDEX[q[:3]];ix=SUFFIX[q[8:]]
        a=np.where(cond[0]+cond[2]>0,self.val[k],self.val[ix])
        b=np.where(cond[0]+cond[3]>0,self.ref[k],self.ref[ix])
        return (a>b).mean(0)
    def vector(self,role,seq):
        q=tuple(seq);key=role,q
        if key not in self.cache:self.cache[key]=self.raw(role,q)-self.origin[role]
        return self.cache[key]
    def response(self,role,c):
        return self.vector(role,ids(c)) if c else np.zeros(PROBES)
    def bias(self,role,prefix,w):
        if not np.any(w):return np.zeros(len(allowed(prefix)))
        q=tuple(prefix)
        pool=np.stack([self.vector(role,q+(x,)) for x in allowed(q)])
        return np.einsum('ij,j->i',pool-self.vector(role,q),w)/PROBES

def normalized(v):
    return v/max(1.e-10,np.sqrt(np.mean(v**2)))

class Head:
    """Main effects, double-centered interaction and a separate reversal contrast."""
    def __init__(self,obs=None):
        self.simple=np.zeros((2,PROBES))
        self.cross=np.zeros((4,PROBES))
        self.gram=np.stack([30.*np.eye(PROBES) for _ in range(4)])
        self.rhs=np.zeros_like(self.cross)
        self.nmain=np.zeros(2,dtype=np.int64)
        self.nflip=0
        self.local=LocalMap(obs if obs is not None else np.vstack((probes(),np.zeros((8,PROBES)))))
        self.component='both'
    def responses(self,grid):
        return [np.stack([self.local.response(k,s) for s in codes]) for k,codes in enumerate(grid)]
    def observe(self,which,x,y):
        self.gram[which]+=x.T@x
        self.rhs[which]+=x.T@y
        self.cross[which]=np.linalg.solve(self.gram[which],self.rhs[which])
    def add(self,ordinary,flip,grid=None,outcome=None,permutation=None):
        for role,better,worse in ordinary:
            diff=features(role,better)-features(role,worse)
            e=1.-self.simple[role]@diff
            if e>0:self.simple[role]+=.42*e*diff/(diff@diff+.07)
            self.nmain[role]+=1
        if grid is not None:
            a,b=self.responses(grid)
            # Include frequency: the surface describes all scheduled executions.
            # Double centering eliminates arbitrary additive rank and gate quality.
            x=(a-a.mean(0))[:,None,:]*(b-b.mean(0))[None,:,:]
            u=-np.array(outcome)
            for k,m in enumerate((a,b)):
                means=u.mean(2-k)
                means-=means.mean(1,keepdims=True)
                reliable=np.where(means[0]*means[1]>0,means.mean(0),0.)
                self.observe(2+k,m-m.mean(0),reliable)
            if permutation is not None:u=u[:,:,permutation]
            z=u-u.mean(1,keepdims=True)-u.mean(2,keepdims=True)+u.mean((1,2),keepdims=True)
            y=np.where(z[0]*z[1]>0,z.mean(0),0.)
            self.observe(0,x.reshape(-1,PROBES),y.ravel())
        if flip:
            contrast=[]
            f=self.local.response
            for r1,r2,g1,g2 in flip:
                contrast.append((f(0,r1)-f(0,r2))*(f(1,g1)-f(1,g2)))
                self.nflip+=1
            self.observe(1,np.stack(contrast),np.ones(len(contrast)))
        assert np.isfinite(self.cross).all() and np.isfinite(self.simple).all()
    def weights(self,which=None):
        w=which or self.component
        a,b=map(normalized,self.cross[:2])
        if w=='both':return normalized(a+b)
        if w=='surface':return a
        if w=='flip':return b
        if w=='ones':return np.ones(PROBES)
        if w=='polarity':return np.full(PROBES,np.sign(self.rhs[1].sum()))
        if w=='mask':return np.zeros(PROBES)
        raise ValueError(w)
    def residual(self,role,partner,amp=1.,scale=1.):
        # Guidance for a code decision is the additive signal plus a context residual.
        base=amp*normalized(self.cross[2+role])
        boost=scale*self.weights()*self.local.response(1-role,partner)
        return base+boost
    def delta(self,role,prefix,h):
        return self.local.bias(role,prefix,h)
    def state(self):
        return dict(mean=self.simple,inter=self.cross,ns=self.nmain,nf=np.array([self.nflip],np.int64),
                    gram=self.gram,rhs=self.rhs,obs=self.local.obs)
    @classmethod
    def from_state(cls,d):
        m=cls(d['obs'])
        m.simple=d['mean'].copy();m.cross=d['inter'].copy()
        m.gram=d['gram'].copy();m.rhs=d['rhs'].copy()
        m.nmain=d['ns'].copy();m.nflip=int(d['nf'][0])
        return m
