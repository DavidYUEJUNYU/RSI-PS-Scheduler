"""Audit the inexpensive mask overlap control in development."""
import numpy as np
import sys
from pathlib import Path
from .semantic import Head
from .io import read,arrays
from .reversal import measure,contrasts
from .bench import utility
def score_code(tape,s):
    from .semantic import ids
    seq=ids(s)
    def part(ob):
        a,op,b=ob
        l,r=tape[a],tape[b]
        if op==8:return l+r
        if op==9:return l-r
        if op==10:return l*r
        return np.divide(l,r,out=np.zeros_like(l),where=abs(r)>=1.e-5)
    return np.where(tape[seq[4]]>tape[seq[6]],part(seq[:3]),part(seq[8:]))
def screen(t,job,style=1):
    area=Path('../sixth')/job/t
    d=arrays(Path('../sixth/lp3')/t/'probe.npz')
    grid=d['grid'].tolist();idx=contrasts(d['s'])
    for file in sorted(area.glob('*/history.json.gz')):
        x=read(file);last=arrays(file.parent/('step%02d.npz'%x['rounds']))
        if 'obs' not in last:
            obs=np.load('../sixth/probes'+t+'.npy')
            last={'obs':obs[np.random.default_rng(8441).choice(len(obs),72,replace=False)].T}
        h=Head(last['obs'])
        p=np.load('../sixth/pairs'+t+'.npy')
        x0,x1=np.split(p[np.random.default_rng(8441).choice(len(p),72,replace=False)].T,2)
        from functools import lru_cache
        @lru_cache(3000)
        def obs(s,k=0):
            a=score_code(x0,s)
            if k or style==0:return 1.*(a>0)
            b=score_code(x1,s)
            if style==1:return 1.*(a>b)
            if style==2:return 1.*(a>0)-1.*(b>0)
            if style==3:return np.tanh(a)-np.tanh(b)
            return np.tanh(a-b)
        X=[];T=[];Y=[];S=[];A=[];B=[]
        a,b=[np.stack([obs(c,k) for c in codes]) for k,codes in enumerate(grid)]
        for row in x['history']:
            m1,m2=[np.stack([obs(c,k) for c in codes]) for k,codes in enumerate(row['grid'])]
            for i,j,u,v in row['flip']:
                X.append((obs(i)-obs(j))*(obs(u,1)-obs(v,1)))
            r,c=m1-m1.mean(0),m2-m2.mean(0)
            z=-utility(np.array(row['stats']))
            z=z-z.mean(1,keepdims=True)-z.mean(2,keepdims=True)+z.mean((1,2),keepdims=True)
            A.extend((r[:,None,:]*c[None,:,:]).reshape(-1,72))
            B.extend(np.where(z[0]*z[1]>0,z.mean(0),0.).ravel())
        X=np.stack(X)
        A=np.stack(A);B=np.array(B)
        def calc(w):
            q=(a*w)@b.T
            return np.round([measure(q,idx[0])[:,0].mean(),measure(q.T,idx[1])[:,0].mean()],3)
        o=np.ones(72)
        vals=[calc(o),calc(o*np.sign(X.sum())),calc(X.sum(0)),calc(X.sum(0)*.3+o*X.sum()/72.)]
        for m,y in [(X,np.ones(len(X))),(A,B)]:
            for k in [.3,3,30]:
                vals.append(calc(np.linalg.solve(m.T@m+k*np.eye(72),m.T@y)))
        G=A.T@A+30.*np.eye(72)
        H=X.T@X+30.*np.eye(72)
        U=np.linalg.solve(G,A.T@B)
        V=np.linalg.solve(H,X.sum(0))
        z=lambda v:v/max(np.linalg.norm(v),1.e-9)
        vals=[calc(o*np.sign(X.sum())),calc(X.sum(0)),calc(U),calc(V)]+[calc(z(U)+amp*z(V)) for amp in (.25,.5,1.,2.,4.)]
        print(t,file.parent.name,job,' '.join('/'.join(str(v) for v in z) for z in vals))
if __name__=='__main__':
    for t in ['gpu','cache']:
        for job in sys.argv[1:]:screen(t,job)
