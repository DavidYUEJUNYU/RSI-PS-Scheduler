"""The evaluator is kept outside the model. A test panel never enters generate()."""
import time,hashlib,zlib
import numpy as np
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor
from . import gpu,cache
from .lang import compile_pair

# Per-episode record: physical cost, four or five measured statistics padded to five,
# number served, actions away from the default and other adapter-specific diagnostics.
NRAW=5
NCOL=15
DOMAINS=dict(gpu=gpu,cache=cache)
TOL=dict(gpu=[50.,.005,.005,.005,.005],cache=[.01],pack=[])
def domain(task):
    if task=='pack':
        from . import pack
        return pack
    return DOMAINS[task]

def policy(task,p=None,mode=None,cal='main',opt=None):
    if mode is None:mode=0 if p is None else 2
    if p is None:p=('0','0')
    return (tuple(p),int(mode),cal,tuple(opt) if opt is not None else ())

def evaluate_one(d,scene,seed,arg):
    p,m,key,opt=arg
    e,r,a,_,log=d.policy_run(scene,seed,p,m,np.array(opt) if opt else None,key)
    h=hashlib.blake2b(np.asarray(a,dtype='<i4').tobytes(),digest_size=8).digest()
    return (e,*r,*([0.]*(5-len(r))),len(a),*log[:8]),int.from_bytes(h,'little')

class Panel:
    """Logical evaluation budgets count all calls. Cache repeated pairs as a speedup only."""
    def __init__(self,task,seeds,scenes=None,key='main',workers=7,limit=200):
        self.task=task
        self.d=domain(task)
        self.seeds=tuple(map(int,seeds))
        self.scenes=tuple(scenes or self.d.SCENES[:4])
        self.work=[(sc,s) for sc in self.scenes for s in self.seeds]
        self.key=key
        self.workers=workers
        self.pool=ThreadPoolExecutor(workers) if workers>1 else None
        self.calls=0
        self.unique=0
        self.maxkeep=limit
        self.keep={}
        self.ref=self.matrix([policy(task,cal=key)])[0][0]
        self.tol=np.array(TOL[task])
        self.calls=0
        self.unique=0

    def close(self):
        if self.pool is not None:self.pool.shutdown()
    def __enter__(self):return self
    def __exit__(self,*exc):self.close()
    def matrix(self,args):
        if not args:raise ValueError('no candidates')
        self.calls+=len(args)
        uniq=list(dict.fromkeys(a for a in args if a not in self.keep))
        self.unique+=len(uniq)
        n=len(self.work);shape=(len(self.scenes),len(self.seeds))
        out={a:self.keep[a] for a in args if a in self.keep}
        if uniq:
            block=max(6,min(48,int(np.ceil(len(uniq)*n/(2*self.workers)))))
            def calc(item):
                a,k=item
                return [evaluate_one(self.d,sc,s,a) for sc,s in self.work[k:k+block]]
            it=((a,k) for a in uniq for k in range(0,n,block))
            stream=self.pool.map(calc,it) if self.pool else map(calc,it)
            for a in uniq:
                obs=[v for k in range(0,n,block) for v in next(stream)]
                r,h=zip(*obs)
                x=np.array(r,dtype=np.float64).reshape(*shape,NCOL)
                y=np.array(h,dtype=np.uint64).reshape(*shape)
                assert np.isfinite(x).all() and x[:,:,0].min()>0 and x[:,:,6].min()>0
                out[a]=(x,y)
                if self.maxkeep:
                    if len(self.keep)>=self.maxkeep:del self.keep[next(iter(self.keep))]
                    self.keep[a]=out[a]
        p,h=zip(*(out[a] for a in args))
        return np.stack(p),np.stack(h)

    def run(self,ps):
        return self.matrix([policy(self.task,p,cal=self.key) for p in ps])

    def scale(self,raw):
        # raw arbitrary leading dimensions followed by (scenes,seeds,NCOL)
        n=len(self.tol)
        assert np.all(raw[...,6]==self.ref[...,6])
        if n==0:return np.zeros(raw.shape[:-1]+(1,))
        return (raw[...,1:n+1]-self.ref[...,1:n+1])/self.tol

    def summarize(self,raw):
        # One vector per program. 0=relative mean cost, 1=relative pooled cost,
        # 2=worst scene-average constraint ratio, 3=per-trace failure rate,
        # 4=max ratio, 5=number of interventions per request, then scene-relative costs.
        main=raw[...,:4,:,:]
        ref=self.ref[:4]
        diff=self.scale(raw)[...,:4,:,:]
        cost=main[...,0].mean((-1,-2))/ref[...,0].mean()
        pooled=(main[...,0]*main[...,6]).sum((-1,-2))/(ref[...,0]*ref[...,6]).sum()
        constraint=diff.mean(-2).max((-1,-2))
        fail=(diff.max(-1)>1+1.e-10).mean((-1,-2))
        worst=diff.max((-1,-2,-3))
        frequency=main[...,7].sum((-1,-2))/ref[...,6].sum()
        scene=main[...,0].mean(-1)/ref[...,0].mean(-1)
        return np.concatenate([np.stack([cost,pooled,constraint,fail,worst,frequency],-1),scene],-1)

def utility(stats):
    # Lower is better. The hard accept/reject gate remains independent.
    z=np.asarray(stats)
    return z[...,0]+.12*z[...,3]+np.where(z[...,2]>1.+1e-10,.12+.025*np.minimum(z[...,2]-1.,10.),0.)

def winner(stats):
    z=np.asarray(stats)
    eligible=np.flatnonzero(z[:,2]<=1+1.e-10)
    if len(eligible)==0:return -1
    return int(eligible[np.argmin(utility(z[eligible]))])
