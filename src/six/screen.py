"""Analyze conditional preferences on held-out development grids. No target evaluation."""
from .reversal import *
from .semantic import ids,probes,PROBES
from .bench import utility
import sys,itertools
from pathlib import Path
def vec(s,tape,k,style):
    seq=ids(s)
    def part(ob):
        a,op,b=ob
        l,r=tape[a],tape[b]
        if op==8:return l+r
        if op==9:return l-r
        if op==10:return l*r
        return np.divide(l,r,out=np.zeros_like(l),where=abs(r)>=1.e-5)
    z=np.where(tape[seq[4]]>tape[seq[6]],part(seq[:3]),part(seq[8:]))
    if k==1:z=1.*(z>0)
    elif style==0:z=np.tanh(z)
    elif style==1:z=1.*(z>0)
    elif style==2:z=np.tanh(z)+1.*(z>0)
    elif style==3:z=np.argsort(np.argsort(z))/len(z)
    return z/np.sqrt(len(z))
def train(hist,tape,style,nmax,learn,match):
    from functools import lru_cache
    @lru_cache(5000)
    def vector(k,c):return vec(c,tape,k,style)
    w=np.zeros((2,tape.shape[1],tape.shape[1]))
    for d in hist:
        grid=d['grid'];stats=np.array(d['stats'])
        if nmax==0:
            z=[(i,j,x,y,k) for _,i,j,x,y,k in d['evidence']['cross']]
        else:
            pair=contrasts(stats)
            z=[(i,j,x,y,0) for i,j,x,y in pair[0]]+[(x,y,i,j,1) for i,j,x,y in pair[1]]
        for k in (0,1):
            S=[v for v in z if v[4]==k or match==0]
            if not S:continue
            x=np.stack([vector(0,grid[0][i])-vector(0,grid[0][j]) for i,j,_,_,_ in S])
            y=np.stack([vector(1,grid[1][a])-vector(1,grid[1][b]) for _,_,a,b,_ in S])
            if learn==0:w[k]+=np.einsum('ij,ik->jk',x,y)
            elif learn==1:
                for a,b in zip(x,y):
                    d=1-np.einsum('i,ij,j->',a,w[k],b)
                    if d>0:w[k]+=.65*d*np.outer(a,b)/((a@a)*(b@b)+.035)
            else:w[k]+=np.diag((x*y).sum(0))
    return w,vector
def show(t,job):
    area=Path('../sixth')/job/t
    d=arrays(Path('../sixth/lp3')/t/'probe.npz')
    grid=d['grid'].tolist()
    ind=contrasts(d['s'])
    real=np.load('../sixth/probes'+t+'.npy')
    rng=np.random.default_rng(8441)
    obs=real[rng.choice(len(real),size=PROBES,replace=False)].T
    tapes=[probes(),obs,np.c_[obs[:,:36],probes()[:,36:]]]
    for file in sorted(area.glob('*/history.json.gz')):
        hist=read(file)['history']
        out=[]
        for it,style,n,l,m in itertools.product(range(len(tapes)),range(3),[0,1],range(3),range(2)):
            w,f=train(hist,tapes[it],style,n,l,m)
            a,b=[np.stack([f(k,q) for q in codes]) for k,codes in enumerate(grid)]
            c=[np.einsum('ij,jk,lk->il',a,w[k],b,optimize=True) for k in (0,1)]
            acc=[measure(c[0],ind[0])[:,0].mean(),measure(c[1].T,ind[1])[:,0].mean()]
            out.append([*acc,it,style,n,l,m])
        print(t,file.parent.name,'means',np.round(np.array(out)[:,:2].mean(0),4),'best',np.round(max(out,key=lambda x:x[0]+x[1]),3),flush=True)
        np.save(area/(file.parent.name+'eval.npy'),out)
if __name__=='__main__':
    for t in ['gpu','cache']:show(t,sys.argv[1])
