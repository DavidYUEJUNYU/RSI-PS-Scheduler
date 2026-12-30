"""Independent replay with the original slow, object-based simulator."""
from .gpu import policy_run, SCENES, HAND
from ..sim import BASE,simulate
from ..safe5 import router
import numpy as np

def parity(seeds,progs=(HAND,('gain + value - cost','gain + value - risk')),new=True):
    N=0;error=0.
    for sc in SCENES:
        for seed in seeds:
            for m,p in [(0,HAND),(3,HAND)]+[(k,p) for k in ([1,2] if new else [1]) for p in progs]:
                E,raw,dest,_,_=policy_run(sc,seed,p,m)
                r=router(p) if m==1 else (lambda a,b,c,d,i,e:int(dest[i])) if m==2 else None
                audit=[]
                y=simulate('rr' if m==3 else BASE,sc,seed,router=r,audit=audit)
                route=np.array([t[4] for t in audit])
                if np.any(dest!=route):
                    k=np.where(dest!=route)[0][0]
                    raise ValueError((sc,seed,m,p,k,audit[k],dest[k]))
                error=max(error,float(np.max(np.abs(np.r_[E,raw]-np.r_[y['e'],y['tt'],y['risk']]))))
                assert error<1.e-8 and y['completed']==len(dest),(m,p,sc,seed,E,raw,y['e'],y['tt'],y['risk'])
                N+=1
    print('Original GPU replay, success',N,'worst absolute distance',error,flush=True)

if __name__=='__main__':parity([6011,6012])
