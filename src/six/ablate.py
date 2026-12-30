"""Paired component removals with deployment programs held fixed. Sensitivity replays never see future arrivals."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from pathlib import Path
from . import gpu,cache
from . import splits as cfg
from .bench import domain,Panel,policy
from .experiment import is_complete,done,check
from .service import tape
from .evaluation import compare_payload,policies
from .io import write,dump,arrays,read,sha

def variants(t):
    if t=='gpu':
        return dict(full={},no_medium={6:100.},no_urgent={11:0.},no_spike_check={18:0.,14:0.},
                    no_shadow={15:0.},no_queue={19:0.},no_drain={5:0.},no_llr={14:0.},
                    near_limit={10:1.,12:1.},extra_margin={10:.65,12:.45})
    return dict(full={},no_bypass={0:0.},no_reset={8:0.},linear_price={3:1.},
                no_credit={4:0.},older_fields={7:0.,8:.04,9:.5,10:0.,11:0.,3:1.})

def components(t,codes,workers):
    keys=variants(t)
    d=domain(t)
    ps=[]
    for name,change in keys.items():
        opt=d.DEPLOY.copy()
        for k,v in change.items():opt[k]=v
        for c in codes:ps.append(policy(t,c,opt=opt) if c is not None else policy(t))
    with Panel(t,cfg.confirmation(t,64),d.SCENES,workers=workers,limit=0) as p:
        out=[];ids=[]
        for i in range(0,len(ps),16):
            raw,h=p.matrix(ps[i:i+16]);out.append(raw);ids.append(h)
        raw=np.stack(out);actions=np.stack(ids)
        return dict(names=np.array(list(keys)),raw=raw,actions=actions,ref=p.ref,seeds=np.array(p.seeds),
                    scenes=np.array(p.scenes),stats=p.summarize(raw))

def tbt(codes,workers):
    # Unchanged nominal execution versus a different uniform policy. Both are also
    # scored by the measured class-specific limits. Other cutoffs change only scoring.
    alt=dict(gpu.ALT)
    limits=np.array([z for z in alt.values()])
    uniform=np.full(4,np.mean(gpu.ALT['main']))
    seed=list(cfg.confirmation('gpu',32));scenes=gpu.SCENES
    shape=(len(codes)+1,len(scenes),len(seed))
    energy=np.empty(shape+(2,));wait=np.empty_like(energy)
    risk=np.empty(shape+(2,len(limits),4))
    diff=np.zeros(shape)
    programs=[gpu.EMPTY]+[gpu.compile_pair(c) if c is not None else None for c in codes]
    from .tbt import interval_counts
    def runner(x):
        i,j=x;sc=scenes[i];s=seed[j];data=gpu.input_gpu(sc,s)
        r0=gpu.base6(sc,s)
        r1=gpu.simulate6(*data,0,gpu.EMPTY,gpu.PARAM,np.empty((1,4),np.int64),uniform,gpu.DUMMY)
        for k,pr in enumerate(programs):
            a,b=r0,r1
            if k and pr is not None:
                a=gpu.simulate6(*data,2,pr,gpu.DEPLOY,r0[3],limits[0],gpu.DUMMY)
                b=gpu.simulate6(*data,2,pr,gpu.DEPLOY,r1[3],uniform,gpu.DUMMY)
            for q,z in enumerate((a,b)):
                E,v,act=z[:3]
                detail=interval_counts(*data,act,limits)
                energy[k,i,j,q]=E;wait[k,i,j,q]=v[0];risk[k,i,j,q]=detail
                if not q:np.testing.assert_array_equal(detail[0],v[1:])
            diff[k,i,j]=np.mean(a[2]!=b[2])
    runner((0,0))
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(runner,[(i,j) for i in range(len(scenes)) for j in range(len(seed)) if i or j]))
    return dict(names=np.array(list(alt)),limits=limits,uniform=uniform,energy=energy,tt=wait,risk=risk,
                different=diff,seeds=np.array(seed),scenes=np.array(scenes))
def run(root,out,tasks,workers=6,reproduce=False):
    root,out=Path(root),Path(out)
    check(out,'components_'+'_'.join(tasks))
    for task in tasks:
        if task=='pack':continue
        loc=out/task/'components'
        if not reproduce and is_complete(loc):continue
        src=root/task/'validation'
        assert is_complete(src)
        x=read(src/'book.json.gz')
        ps=policies(x['db'])
        codes=[ps[r['online_12']][0] if ps[r['online_12']][1]==2 else None for r in x['picked']]
        for name in (['components','thresholds'] if task=='gpu' else ['components']):
            z=components(task,codes,workers) if name=='components' else tbt(codes,workers)
            if reproduce:compare_payload(z,arrays(root/task/'components'/(name+'.npz')))
            dump(loc/(name+'.npz'),**z)
            print('VALIDATED',task,name,flush=True)
        write(loc/'source.json',dict(calibration=sha(src/'book.json.gz'),programs=codes))
        done(loc)
