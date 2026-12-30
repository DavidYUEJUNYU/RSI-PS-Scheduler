"""Sample feasible causal actions from one warm-up replay on source training inputs."""
import numpy as np
from .bench import domain
from .evidence import START
from .semantic import PROBES
def obtain(task,seeds,pairs=False):
    d=domain(task)
    storage=[]
    for sc in d.SCENES[:4]:
        for s in seeds:
            tape=np.empty((24000,10))
            *_,trail=d.policy_run(sc,s,START,tape=tape)
            data=tape[:trail[10]]
            if pairs:
                ref=np.zeros_like(data[:,:8])
                q=data[data[:,9]==1]
                if len(q):
                    lookup={int(v[8]):v[:8] for v in q}
                    for i,t in enumerate(data[:,8]):ref[i]=lookup[int(t)]
                storage.append(np.column_stack((data[:,:8],ref)))
            else:storage.append(data[:,:8].copy())
    return np.concatenate(storage)
def sample(task,seeds,n=PROBES):
    x=obtain(task,seeds,pairs=True)
    rng=np.random.default_rng(8441)
    return x[rng.choice(len(x),size=n,replace=len(x)<n)].T
if __name__=='__main__':
    for t in ('gpu','cache'):
        a=obtain(t,[9632,9650],True)
        print(t,a.shape,a.mean(0))
        np.save('../sixth/pairs'+t+'.npy',a)
