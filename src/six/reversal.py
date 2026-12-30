"""Independent crossover challenge. No generated program is selected using these scores."""
from itertools import combinations
from contextlib import ExitStack
import numpy as np
from .bench import Panel,utility
from .evidence import panel_stats
from .semantic import uniform,features,Head
from .io import arrays,dump,write,read
def challenge(task,seed,panels,m=32):
    # Deliberately sample both modules independently. No winner is pre-specified.
    grid=list(map(list,zip(*uniform(seed,m))))
    stats,behavior=panel_stats(panels,grid)
    return grid,stats,behavior
def contrasts(stats,threshold=.0002):
    cost=utility(stats)
    out=[]
    for role in (0,1):
        z=cost.swapaxes(1,2) if role else cost
        entries=[]
        for a,b in combinations(range(z.shape[1]),2):
            d=z[:,b]-z[:,a]
            win=np.flatnonzero(d.min(0)>threshold)
            lose=np.flatnonzero(d.max(0)<-threshold)
            # One strongest witness per changed pair. Second panel is mandatory.
            if len(win) and len(lose):
                x=win[np.argmax(d[:,win].min(0))]
                y=lose[np.argmin(d[:,lose].max(0))]
                entries.append((a,b,x,y))
        out.append(np.asarray(entries,dtype=int).reshape(-1,4))
    return out

def probe_scores(h,grid):
    a,b=[np.stack([features(k,q) for q in codes]) for k,codes in enumerate(grid)]
    main=a@h.simple[0][:,None]+(b@h.simple[1])[None,:]
    r,g=h.responses(grid)
    from .semantic import normalized
    main=(r@normalized(h.cross[2])[:,None]+(g@normalized(h.cross[3]))[None,:])/r.shape[1]
    inter=(r*h.weights())@g.T/r.shape[1]
    return main,inter

def measure(vals,index):
    # Rows are varied and columns are the partner. First row wins on first partner.
    a,b,j,k=index.T
    u=vals[a,j]-vals[b,j]
    v=vals[a,k]-vals[b,k]
    def acc(z):return (z>1.e-7)+.5*(np.abs(z)<=1.e-7)
    return np.stack([acc(u-v),.5*(acc(u)+acc(-v)),acc(u)*acc(-v),u-v],1)
if __name__=='__main__':
    from pathlib import Path
    import sys
    for t in ['gpu','cache']:
        base=Path('../sixth')/sys.argv[1]/t
        if len(sys.argv)>2:
            with ExitStack() as st:
                grid,stats,b=challenge(t,6712,[st.enter_context(Panel(t,range(i,i+6),workers=4,limit=0)) for i in (9256,9281)],40)
            dump(base/'probe.npz',s=stats,b=b,grid=np.array(grid))
        d=arrays(base/'probe.npz')
        grid=d['grid'].tolist()
        ind=contrasts(d['s'])
        print(t,len(ind[0]),len(ind[1]))
        for path in sorted(base.glob('*/step*.npz')):
            if path.stem[-1] not in '058':continue
            h=Head.from_state(arrays(path))
            m,c=probe_scores(h,grid)
            for r,I in enumerate(ind):
                v=measure((m+c).T if r else m+c,I)
                print(path.parent.name,path.name,r,'basis',np.round(v.mean(0),3),'W',round(np.linalg.norm(h.cross),2),flush=True)
