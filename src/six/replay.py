"""Reconstruct every intervention, preference and decision without loading a language model."""
import json,time,random,math
from contextlib import ExitStack
from pathlib import Path
import numpy as np
from .bench import Panel,utility
from .semantic import FIELDS,Head,draw,audit_rows,uniform
from .evidence import combine,choose,labels,examples,review,panel_stats,START,summary
from .writer import diagnosis,hint
from .probes import sample
from .controls import schedule
from .io import sha,read,write,arrays
from .experiment import archive_choice,is_complete
from . import splits as cfg
from ..learner import fingerprint

def checkpoint(path,fid,name,h=None):
    assert sha(path)==fid
    w=arrays(path)
    low={k:v for k,v in w.items() if k.endswith('_A') or k.endswith('_B')}
    assert sum(x.size for x in low.values())==38912 and fingerprint(low)==name
    if h:
        for key,v in h.state().items():
            np.testing.assert_allclose(w[key],v,atol=2e-9,rtol=2e-9,err_msg=key)
    return w

def gradient(d,parent,expected):
    u=d['gradient'];n=len(d['train'])
    assert d['before']==parent
    assert (d['before']!=d['after'])==(n!=0)
    assert u['steps']==len(u['norm'])==len(u['loss'])==(expected if n else 0)
    assert len(u['before'])==len(u['after'])==n
    if n:
        assert np.isfinite(np.asarray(u['loss']+u['norm'])).all()
        assert np.isfinite(np.asarray(u['before']+u['after'])).all()
        assert max(u['norm'])>0
    return d['after']

def identical(a,b):
    # Compare all evidence including the ordering and the pair indices.
    if isinstance(a,(int,float)):
        assert math.isclose(a,b,rel_tol=1.e-10,abs_tol=1.e-10),(a,b)
    elif isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:identical(a[k],b[k])
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b)
        for x,y in zip(a,b):identical(x,y)
    else:assert a==b,(a,b)

def check_live(path,x,panels=None,probe=None):
    parent=START;last='';seen=[]
    a=x['arm'];n=x['n'];task=x['task']
    assert x['start']==list(START) and x['rounds']==len(x['history']) and x['extra']
    learning=a in ('online','nodiag','stable','adapt')
    guided=a in ('online','prompt','stable','adapt')
    if learning:
        if probe is None:probe=arrays(path/f"step{x['rounds']:02}.npz")['obs']
        h=Head(probe)
    before=x['initial_adapter']
    if x.get('init_file_sha') and a=='adapt':
        source=path.parents[2]/x['transfer_source']/path.parent.name/'online'/f'step{cfg.STEPS:02}.npz'
        assert sha(source)==x['source_sha'] and sha(path/'initial.npz')==x['init_file_sha']
        initial=arrays(path/'initial.npz')
        w=arrays(source)
        for k in w:
            if k.endswith('_A') or k.endswith('_B'):np.testing.assert_array_equal(w[k],initial[k])
        checkpoint(path/'initial.npz',x['init_file_sha'],before,h)
    for j,d in enumerate(x['history']):
        if a in ('blind','urn'):parent=START
        assert d['step']==j+1 and tuple(d['parent'])==parent
        seed=x['seed']*37+2*j+500
        assert seed+1==d['code_seed']
        if a!='urn':audit_rows(d['rows'],seed+1,n)
        else:
            p=uniform(seed+1,n)
            assert d['rows']==[dict(role=k,code=t[k]) for k in (0,1) for t in p]
        grid=combine(d['rows'],n,parent)
        assert grid==d['grid']
        stats=np.asarray(d['stats']);dig=np.asarray(d['behavior'],dtype=np.uint64)
        assert np.isfinite(stats).all() and stats.shape[:3]==(2,2*n+1,2*n+1)
        if panels is not None:
            v,c=panel_stats(panels,grid)
            np.testing.assert_allclose(v,stats,atol=1.e-11,rtol=1.e-11)
            assert np.array_equal(c,dig),(task,a,j,'trace')
        if guided:
            idea=d['idea']
            assert idea['seed']==seed and len(idea['p'])==8
            assert abs(sum(idea['p'])-1)<1.e-5 and min(idea['p'])>=0
            assert idea['field']==FIELDS[draw(idea['p'],random.Random(seed).random())]
            assert idea['prompt']==diagnosis(task,parent,stats[:,0,0,:].mean(0),last)
            assert d['note']=='Current pair: '+parent[0]+' and '+parent[1]+'. '+hint(idea)
        else:assert not d['idea'] and not d['note']
        ev=labels(stats,dig,grid)
        identical(ev,d['evidence'])
        pair=choose(stats)
        assert list(pair)==d['selected']
        last=summary(stats,grid,pair)
        assert last==d['summary']
        main,flips=examples(grid,ev)
        if a=='stable':flips=[]
        old=review(seen,main);seen.extend(main)
        train=main+old if learning and main else []
        identical(train,d['train']);identical(old,d['replay']);identical(flips,d['flip'])
        if learning:
            before=gradient(d,before,x['steps'])
            h.add(train,flips,grid,utility(stats))
            if d['weights']:checkpoint(path/f'step{j+1:02}.npz',d['weights'],d['after'],h)
        else:assert d['before'] is None and d['after'] is None and not d['gradient']
        parent=(grid[0][pair[0]],grid[1][pair[1]])
        assert tuple(d['child'])==parent
    assert before==x['final_adapter'] and tuple(x['deploy'])==parent
    if (path/'archive.json').is_file():identical(archive_choice(x),read(path/'archive.json'))
    return len(x['history'])*2*(2*n+1)**2*4*len(x['panels'][0])

def check_shared(path,ref,arm):
    rec=read(path/'history.json.gz')
    assert rec['arm']==arm and rec['seed']==ref['seed'] and rec['task']==ref['task']
    before=ref['initial_adapter']
    plans=schedule(ref,arm)
    assert len(plans)==len(rec['steps'])==ref['rounds']
    for prev,step,train in zip(ref['history'],rec['steps'],plans):
        identical(step['train'],train)
        assert step['lr']==prev['gradient']['lr']
        before=gradient(step,before,ref['steps'])
    w=checkpoint(path/'adapter.npz',rec['weights'],before)
    t=arrays(path.parent/'online'/f"step{ref['rounds']:02}.npz")
    for k in Head.from_state(t).state():assert np.array_equal(t[k],w[k])

def audit_rep(root,task,r,workers=4,full=False,arms=None):
    rep=cfg.folders(root,task,r)
    arms_override=arms is not None
    arms=arms or cfg.LIVE+cfg.SHARED
    count=0
    with ExitStack() as stack:
        split=cfg.ranges(task,r)
        panels=[stack.enter_context(Panel(task,v,workers=workers,limit=650)) for v in split] if full else None
        probe=sample(task,[s[0] for s in split]) if full else None
        for a in arms:
            p=rep/a
            assert is_complete(p),p
            if a in cfg.SHARED:
                check_shared(p,read(rep/'online'/'history.json.gz'),a)
                continue
            x=read(p/'history.json.gz')
            assert x['task']==task and x['arm']==a and x['seed']==cfg.seed(task,r)
            assert x['panels']==[list(s) for s in split]
            assert x['rounds']==cfg.STEPS and x['n']==cfg.WIDTH
            count+=check_live(p,x,panels,probe)
        if task=='pack' and not arms_override:
            for a in ('gpu2','cache2','fresh2'):
                p=rep/a
                assert is_complete(p)
                x=read(p/'history.json.gz')
                assert x['rounds']==2 and x['arm']=='adapt' and x['seed']==cfg.seed(task,r)
                count+=check_live(p,x,panels,probe)
    return count

def audit(root,out,tasks,begin=0,end=cfg.REPS,workers=4,full=False,arms=None):
    from .experiment import check
    check(out, ('live_replay_' if full else 'ledger_audit_')+'_'.join(tasks))
    z={}
    for task in tasks:
        for r in range(begin,end):
            t=time.perf_counter()
            count=audit_rep(root,task,r,workers,full,arms)
            print('Verified',task,r,'grid episodes',count,'simulation' if full else 'ledger',round(time.perf_counter()-t,2),flush=True)
            z[f'{task}_{r:02}']=count
    write(Path(out)/('training_replay.json' if full else 'training_audit.json'),dict(full=full,counts=z,total=sum(z.values())))
