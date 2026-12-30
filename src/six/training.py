"""A live feedback loop. The current Qwen weights write every proposed program."""
import time,random,os
from pathlib import Path
import numpy as np
from .probes import sample
from .semantic import uniform,Head,ids
from .bench import Panel,domain,utility
from .evidence import combine,choose,labels,examples,review,panel_stats,START,summary
from .writer import Writer6,diagnosis,hint,AMP,SCALE,LR,STEPS
from .io import utc,dump,write,read,arrays,telemetry,sha
from ..learner import fingerprint

def restore(w,path):
    z=arrays(path)
    w.restore({k:z[k] for k in w.adapt})
    return Head.from_state(z)

def put_weights(w,h,path):
    dump(path,**w.snapshot(),**h.state())
    return sha(path)

def adapt_id(w):return fingerprint(w.snapshot())

def live(w,path,task,panels,seed,arm='online',rounds=8,n=6,
         amp=AMP,scale=SCALE,lr=LR,steps=STEPS,checks=None,init=None,quiet=False,keepall=True,extra=True):
    path=Path(path)
    learning=arm in ('online','nodiag','plainlive','stable','adapt')
    guided=arm in ('online','prompt','plainlive','stable','adapt')
    path.mkdir(parents=True,exist_ok=True)
    if w:
        w.reset(seed)
        h=restore(w,init) if init else Head(sample(task,[p.seeds[0] for p in panels]) if learning else None)
        first=adapt_id(w)
    else:
        assert arm=='urn';h=Head();first=None
    z=dict(task=task,arm=arm,seed=seed,n=n,rounds=rounds,amp=amp,scale=scale,lr=lr,steps=steps,
           extra=extra,initial_adapter=first,init_file_sha=sha(init) if init else None,
           panels=[a.seeds for a in panels],start=START,env=w.info.copy() if w else {},utc=utc(),history=[])
    parent=START
    replay=[];last=''
    timer=time.perf_counter()
    if checks:checks(0,w,h,parent)
    for j in range(rounds):
        tick=time.perf_counter()
        if arm in ('blind','urn'):parent=START
        seed_j=seed*37+j*2+500
        s=np.mean([a.summarize(a.run([parent])[0])[0] for a in panels],axis=0)
        idea=w.explain(diagnosis(task,parent,s,last),seed_j) if guided else None
        issue='Current pair: '+parent[0]+' and '+parent[1]+'. '+hint(idea) if guided else ''
        if arm=='urn':
            p=uniform(seed_j+1,n)
            rows=[dict(role=k,code=x[k]) for k in (0,1) for x in p]
        else:
            rows=w.generate(task,n,seed_j+1,h if learning else None,
                   parent if arm!='blind' else (None,None),note=issue,
                   explore=True,amp=amp,scale=scale,show=False)
        grid=combine(rows,n,parent,extra)
        gen=time.perf_counter()
        stats,dig=panel_stats(panels,grid)
        ev=labels(stats,dig,grid)
        pair=choose(stats)
        last=summary(stats,grid,pair)
        main,flips=examples(grid,ev,'pooled' if arm=='plainlive' else 'stable')
        if arm in ('stable','plainlive'):flips=[]
        old=review(replay,main)
        train=main+old if learning and main else []
        replay+=main
        before=adapt_id(w) if learning else None
        mid=time.perf_counter()
        if learning:
            cur_lr=lr*(1.-.72*(j/max(1,rounds-1))**1.5)
            update=w.update(task,train,lr=cur_lr,steps=steps)
            update['lr']=cur_lr
            if arm in ('stable','plainlive'):h.add(train,[])
            else:h.add(train,flips,grid,utility(stats))
        else:update={}
        final=adapt_id(w) if learning else None
        stored=None
        if learning and (keepall or j+1==rounds):
            stored=put_weights(w,h,path/f'step{j+1:02}.npz')
        new=(grid[0][pair[0]],grid[1][pair[1]])
        info=dict(step=j+1,parent=parent,idea=idea,note=issue,code_seed=seed_j+1,rows=rows,grid=grid,
                  stats=stats.tolist(),behavior=dig.tolist(),evidence=ev,selected=pair,summary=last,child=new,
                  replay=old,train=train,flip=flips,before=before,after=final,gradient=update,weights=stored,
                  elapsed_s=[gen-tick,mid-gen,time.perf_counter()-mid])
        z['history'].append(info)
        if not quiet:
            print(task,arm,seed,j+1,'choice',pair,'cost',round(float(stats[:,pair[0],pair[1],0].mean()),4),
                  'main',len(main),'flip',len(flips),'lr',lr,'seconds',np.round(info['elapsed_s'],2),flush=True)
        parent=new
        if checks:checks(j+1,w,h,parent)
    z.update(elapsed_s=time.perf_counter()-timer,deploy=parent,
             evaluation_budget=rounds*((n*(2 if extra else 1)+1)**2+1)*sum(len(a.work) for a in panels),
             final_adapter=adapt_id(w) if w else None)
    write(path/'history.json.gz',z)
    return z

def load_writer(path):
    import torch
    torch.set_num_threads(2)
    return Writer6(path)
