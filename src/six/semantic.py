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

def primitive():
    v=probes()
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
            byrole[0][a,8+j,b]=np.tanh(s)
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

class Head:
    """Additive and crossed preference components. Always trainable without CUDA."""
    def __init__(self):
        self.simple=np.zeros((2,PROBES))
        self.cross=np.zeros((PROBES,PROBES))
        self.nmain=np.zeros(2,dtype=np.int64)
        self.nflip=0

    def add(self,ordinary,flip):
        # Passive-aggressive updates with a small ridge in the denominator.
        # An intervention contrast has no additive program or partner main effect.
        for role,better,worse in ordinary:
            diff=features(role,better)-features(role,worse)
            e=1.-self.simple[role]@diff
            if e>0:self.simple[role]+=.42*e*diff/(diff@diff+.07)
            self.nmain[role]+=1
        for rank1,rank2,gate1,gate2 in flip:
            x=features(0,rank1)-features(0,rank2)
            y=features(1,gate1)-features(1,gate2)
            e=1.-np.einsum('i,ij,j->',x,self.cross,y)
            if e>0:self.cross+=.65*e*np.outer(x,y)/((x@x)*(y@y)+.035)
            self.nflip+=1
        assert np.isfinite(self.cross).all() and np.isfinite(self.simple).all()

    def residual(self,role,partner,amp=1.,scale=1.):
        v=features(1-role,partner)
        z=np.einsum('ij,j->i',self.cross.T if role else self.cross,v)
        return amp*self.simple[role]+scale*z

    def state(self):
        return dict(mean=self.simple,inter=self.cross,ns=self.nmain,nf=np.array([self.nflip],np.int64))
    @classmethod
    def from_state(cls,d):
        m=cls()
        m.simple=d['mean'].copy();m.cross=d['inter'].copy()
        m.nmain=d['ns'].copy();m.nflip=int(d['nf'][0])
        return m
