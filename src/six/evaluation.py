"""Three distinct operations: validation, fixed-program confirmation and ablation.
The policy registry preserves program equivalence across all paired comparisons.
"""
from pathlib import Path
import time,hashlib,math
import numpy as np
from . import splits as cfg
from .bench import Panel,policy,winner,domain,utility
from .io import read,write,dump,sha,arrays
from .experiment import check,archive_choice,done,is_complete
from .generate import get_arms
from .evidence import START

def registers(task):
    db=[];lookup={}
    def add(p,mode=None,cal='main',opt=None):
        k=policy(task,p,mode,cal,opt)
        if k not in lookup:
            lookup[k]=len(db);db.append(k)
        return lookup[k]
    assert add(None)==0
    return db,add
def policies(z):
    return [(tuple(p),m,key,tuple(o)) for p,m,key,o in z]

def v5(task,r):
    return read(cfg.ROOT/'study5'/task/'test'/'roster.json')['paired'][r][0]

def basegroups(task,r,rep,add):
    d=domain(task)
    arms=dict(base=0,start=add(START),expert=add(d.EXPERT))
    if task=='gpu':
        arms.update(round_robin=add(('0','0'),3),v5=add(v5(task,r),1),v5_new=add(v5(task,r)),
                    hand=add(d.HAND),engine=add(('0','0')),always=add(('1','1')))
    elif task=='cache':
        arms.update(v5=add(v5(task,r),1),v5_new=add(v5(task,r)),hand=add(d.HAND),
                    engine=add(('0','0')),always=add(('1','1')))
    else:
        arms.update(first_fit=add(('0','0'),3),worst_fit=add(('0','0'),4))
    for a in cfg.LIVE:
        h=read(rep/a/'history.json.gz')
        best=archive_choice(h)
        arms['search_'+a]=add(best[4]) if best else 0
        if a not in ('urn','blind'):
            arms['end_'+a]=add(h['deploy'])
        if a=='online':
            for step in h['history']:
                arms['parent_%02d'%step['step']]=add(step['child'])
    return arms

def calc(panel,args,batch=40):
    for i in range(0,len(args),batch):
        v,h=panel.matrix(args[i:i+batch])
        yield v,h

def sig(behavior):
    return [hashlib.blake2b(np.asarray(a,dtype='<u8').tobytes(),digest_size=12).hexdigest() for a in behavior]
def same(x,y):
    np.testing.assert_allclose(x,y,rtol=3e-10,atol=3e-10)

def validate_one(p,ps):
    evidence=[];metrics=[]
    for raw,trail in calc(p,ps):
        metrics.append(p.summarize(raw));evidence.extend(sig(trail))
    return np.concatenate(metrics),evidence

def validate(root,out,tasks,workers=7,reproduce=False):
    root,out=Path(root),Path(out)
    check(out,'calibration_'+'_'.join(tasks))
    for task in tasks:
        tick=time.perf_counter()
        loc=out/task/'validation'
        if not reproduce and is_complete(loc):continue
        db,add=registers(task)
        picks=[];catalog=[];audit=[]
        with Panel(task,cfg.calibration(task),workers=workers,limit=450) as panel:
            for r in range(cfg.REPS):
                rep=cfg.folders(root,task,r)
                raw=get_arms(root,task,r)
                choices=basegroups(task,r,rep,add)
                indices={a:[add(p) for p in v] for a,v in raw.items()}
                ev={}
                # Use only 12. Equal draws and equal witnesses, including unsuccessful draws.
                ids=sorted(set(i for x in indices.values() for i in x[:cfg.PICK]))
                z,h=validate_one(panel,[db[i] for i in ids])
                position={v:i for i,v in enumerate(ids)}
                for a,ix in indices.items():
                    arr=z[[position[i] for i in ix[:cfg.PICK]]]
                    ev[a]={}
                    for n in (1,4,cfg.PICK):
                        i=winner(arr[:n])
                        choices[a+'_'+str(n)]=ix[i] if i>=0 else 0
                        ev[a][str(n)]=i
                picks.append(choices);catalog.append(indices)
                audit.append(dict(index=ids,stats=z.tolist(),digests=h,selected=ev))
                if r%4==3:print(task,'validation',r+1,'elapsed',round(time.perf_counter()-tick,2),flush=True)
            obj=dict(task=task,db=db,direct=catalog,picked=picks,evidence=audit,
                     seeds=list(panel.seeds),scenes=panel.scenes)
        if reproduce:
            orig=read(root/task/'validation'/'book.json.gz')
            assert policies(orig['db'])==db and orig['direct']==catalog and orig['picked']==picks
            for old,new in zip(orig['evidence'],audit):
                same(old['stats'],new['stats'])
                for k in ('index','selected','digests'):assert old[k]==new[k]
        write(loc/'book.json.gz',obj)
        done(loc)

def indices(book,raw):
    selected=book['direct'] if raw else book['picked']
    return sorted(set((i for z in selected for ids in z.values() for i in ids) if raw else
                      (i for z in selected for i in z.values()))|{0})

def score_unique(p,db,seq,detail):
    """Save physical metrics for deployable programs. Compact direct rows still retain seed-wise costs."""
    summary=[];trace=[];byseed=[];byprogram=[];logs=[]
    for raw,trail in calc(p,[db[i] for i in seq],batch=20 if detail else 64):
        summary.extend(p.summarize(raw))
        if detail:
            logs.append(raw);trace.append(trail)
        else:
            # Preserve all scene means, per-seed cost and failure, the full action hash and worst risks.
            v=p.scale(raw)
            fail=(v.max(-1)>1.+1e-10)
            main=raw[:,:4]
            byseed.append(np.stack((main[:,:,:,0].mean(1),fail[:,:4].mean(1),
                             (main[:,:,:,0]*main[:,:,:,6]).sum(1)),axis=2))
            byprogram.append(np.concatenate([raw.mean(2),v.max(2),fail.mean(2)[:,:,None]],axis=2))
            trace.extend(sig(trail))
    payload=dict(ids=np.array(seq,dtype=int),stats=np.asarray(summary),seeds=np.asarray(p.seeds),
                 scenes=np.asarray(p.scenes),ref=p.ref)
    if detail:payload.update(raw=np.concatenate(logs),actions=np.concatenate(trace))
    else:payload.update(means=np.concatenate(byprogram),seed_cost=np.concatenate(byseed),
                        digest=np.asarray(trace,dtype='S24'))
    return payload

def compare_payload(x,y):
    assert x.keys()==y.keys()
    for k,v in x.items():
        if v.dtype.kind=='f':same(v,y[k])
        else:assert np.array_equal(v,y[k]),k

def confirm(root,out,tasks,workers=7,reproduce=False):
    root,out=Path(root),Path(out)
    check(out,'confirmation_'+'_'.join(tasks))
    for task in tasks:
        src=root/task/'validation'
        assert is_complete(src)
        book=read(src/'book.json.gz')
        db=policies(book['db'])
        tick=time.perf_counter()
        loc=out/task/'test'
        if not reproduce and is_complete(loc):continue
        # Separate pools to keep the maximum RAM independent of the arm count.
        for detail in (True,False):
            mode='deployment' if detail else 'direct'
            count=256 if detail else 64
            scenes=domain(task).SCENES if detail else domain(task).SCENES[:4]
            seq=indices(book,not detail)
            step=128 if detail else 512
            with Panel(task,cfg.confirmation(task,count),scenes=scenes,workers=workers,limit=0) as p:
                for start in range(0,len(seq),step):
                    name=f'{mode}_{start:05}.npz'
                    x=score_unique(p,db,seq[start:start+step],detail)
                    if reproduce:compare_payload(x,arrays(root/task/'test'/name))
                    dump(loc/name,**x)
                    print(task,mode,min(start+step,len(seq)),len(seq),'elapsed',round(time.perf_counter()-tick,1),flush=True)
        write(loc/'source.json',dict(book_hash=sha(src/'book.json.gz')))
        done(loc)
def result(root,task,detail=True,fields=None):
    root=Path(root)
    area=root/task
    assert is_complete(area/'test')
    src=area/'validation'/'book.json.gz'
    assert sha(src)==read(area/'test'/'source.json')['book_hash']
    book=read(src);db=policies(book['db'])
    mode='deployment' if detail else 'direct'
    out={}
    for loc in sorted((area/'test').glob(mode+'_*.npz')):
        with np.load(loc,allow_pickle=False) as d:
            for key in d.files:
                if key in ('ref','seeds','scenes'):
                    if key not in out:out[key]=d[key]
                    else:same(out[key],d[key]) if key=='ref' else np.testing.assert_array_equal(out[key],d[key])
                elif fields is None or key in fields or key=='ids':
                    out.setdefault(key,[]).append(d[key])
    for k,v in out.items():
        if isinstance(v,list):out[k]=np.concatenate(v)
    assert out['ids'].tolist()==indices(book,not detail)
    pos={v:i for i,v in enumerate(out['ids'])}
    ix={}
    picks=book['picked' if detail else 'direct']
    for a in picks[0]:
        ix[a]=np.array([pos[r[a]] if detail else [pos[i] for i in r[a]] for r in picks])
    return out,ix,db
