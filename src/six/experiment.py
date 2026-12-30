"""Training orchestrator. Existing complete repetitions are verified and resumed separately."""
import sys,time,os,json,platform,shutil,subprocess
import numpy as np
from contextlib import ExitStack
from pathlib import Path
from .training import live,load_writer,adapt_id,put_weights,restore
from .controls import schedule
from .io import read,write,sha,dump,telemetry,utc,arrays
from .bench import Panel,utility
from .semantic import Head
from . import splits as cfg

def check(root,stage,model=None):
    # Fit and version checks run before each batch, with no cloud provider.
    root=Path(root)
    cmd=[sys.executable,'-B','-X','utf8',str(cfg.ROOT/'preflight6.py'),stage]
    if model:cmd.extend(['--model',str(model),'--check-weights'])
    env=json.loads(subprocess.check_output(cmd))
    if model and env['vram_free_total_mib'][0]<3700:
        raise RuntimeError('Local GPU is busy. Close other GPU jobs or retry on this computer.')
    print('preflight',env,flush=True)
    tag=env['utc'].replace(':','').replace('+','_')
    write(root/'machine'/(stage+'_'+tag+'.json'),env)
    return env

def shared(w,path,x,arm,head):
    path=Path(path)
    w.reset(x['seed'])
    assert adapt_id(w)==x['initial_adapter']
    plan=schedule(x,arm)
    rec=dict(seed=x['seed'],task=x['task'],arm=arm,source='online',utc=utc(),steps=[])
    for row,train in zip(x['history'],plan):
        assert len(train)==len(row['train'])
        grad=row['gradient']
        current=adapt_id(w)
        info=w.update(x['task'],train,lr=grad['lr'],steps=x['steps'])
        assert info['steps']==grad['steps']
        rec['steps'].append(dict(train=train,before=current,after=adapt_id(w),lr=grad['lr'],gradient=info))
    # Conditioning on the same observed cost surface isolates the Qwen parameter comparison.
    rec['weights']=put_weights(w,head,path/'adapter.npz')
    write(path/'history.json.gz',rec)
    return rec

def archive_choice(x):
    # Applies to all arms, including the independent non-adaptive trials.
    # Never pass the result of this aggregation to the next independent draw.
    best=None
    for row in x['history']:
        s=np.array(row['stats']);u=utility(s).mean(0)
        z=np.where(s[...,2].max(0)<=1.+1e-10,u,np.inf)
        i,j=map(int,np.unravel_index(z.argmin(),z.shape))
        if np.isfinite(z[i,j]) and (best is None or z[i,j]<best[0]):
            best=(float(z[i,j]),int(row['step']),i,j,[row['grid'][0][i],row['grid'][1][j]])
    return best

def is_complete(p):
    p=Path(p)
    if not (p/'complete.json').exists():return False
    for f,h in read(p/'complete.json').items():
        assert sha(p/f)==h,(p,f)
    return True
def done(p):
    p=Path(p)
    write(p/'complete.json',{f.name:sha(f) for f in p.iterdir() if f.is_file() and f.name!='complete.json' and not f.name.endswith('.tmp')})

def train(root,model,tasks,begin=0,end=cfg.REPS,arms=None,workers=7):
    root=Path(root);arms=arms or cfg.LIVE+cfg.SHARED
    check(root,'training_'+'_'.join(tasks),model)
    w=load_writer(model)
    for task in tasks:
        for r in range(begin,end):
            rep=cfg.folders(root,task,r)
            if all(is_complete(rep/a) for a in arms):continue
            with ExitStack() as stack:
                panels=[stack.enter_context(Panel(task,v,workers=workers,limit=650)) for v in cfg.ranges(task,r)]
                for a in arms:
                    path=rep/a
                    if is_complete(path):continue
                    start=time.perf_counter()
                    for p in panels:p.keep.clear()
                    before=sum(p.unique for p in panels)
                    print('BEGIN',utc(),task,r,a,flush=True)
                    w.t.cuda.reset_peak_memory_stats()
                    with telemetry(path/'power.json'):
                        if a in cfg.LIVE:
                            x=live(w,path,task,panels,cfg.seed(task,r),a,cfg.STEPS,cfg.WIDTH,
                                   keepall=a=='online',quiet=True)
                            write(path/'archive.json',archive_choice(x))
                            naccepted=sum(d['parent']!=d['child'] for d in x['history'])
                            updates=sum(d['gradient'].get('steps',0) for d in x['history'])
                        else:
                            src=rep/'online'
                            assert is_complete(src)
                            x=read(src/'history.json.gz')
                            h=Head.from_state(arrays(src/f'step{cfg.STEPS:02}.npz'))
                            record=shared(w,path,x,a,h)
                            naccepted=None;updates=sum(i['gradient']['steps'] for i in record['steps'])
                    info=dict(accepted=naccepted,updates=updates,
                              logical_episodes=x['evaluation_budget'] if a in cfg.LIVE else 0,
                              uncached_panel_runs=sum(p.unique for p in panels)-before,
                              probe_episodes=8 if a in ('online','nodiag','stable') else 0,
                              vram_peak_mib=round(w.t.cuda.max_memory_allocated()/2**20,2))
                    write(path/'effort.json',info)
                    done(path)
                    print('COMPLETE',task,r,a,round(time.perf_counter()-start,1),info,flush=True)
