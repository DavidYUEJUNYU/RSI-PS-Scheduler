"""Freeze model outputs before any validation. No simulator call in this module."""
import time
from pathlib import Path
from .io import arrays,read,write,sha,telemetry
from .semantic import Head,audit_rows,uniform
from .experiment import check,is_complete,done
from .controls import replay_head
from .training import adapt_id,restore,load_writer
from . import splits as cfg

def specs(task,phase='source'):
    # (source task, weight checkpoint, action model, mask)
    frozen=(task,'base',None,'mask')
    if phase=='zero':
        assert task=='pack'
        z=dict(frozen=frozen,uniform=None)
        for key in ('gpu','cache'):
            z['from_'+key]=(key,'online','online','both')
            z['lora_'+key]=(key,'online',None,'mask')
            z['head_'+key]=(key,'base','online','both')
        return z
    if phase=='few':
        assert task=='pack'
        return {arm:(task,arm,arm,'both') for arm in ('fresh2','gpu2','cache2')}
    z={'online':(task,'online','online','both'),
       'lora':(task,'online',None,'mask'),
       'head':(task,'base','online','both'),
       'shuffle':(task,'online','shuffle','both'),
       'masked':(task,'online','online','mask'),
       'stable':(task,'stable','stable','mask'),
       'nodiag':(task,'nodiag','nodiag','both'),
       'r03':(task,'r03','r03','both'),
       'r06':(task,'r06','r06','both')}
    for arm in cfg.SHARED:
        z[arm]=(task,arm,'online','both')
        z[arm+'_lora']=(task,arm,None,'mask')
    if task!='pack':
        z.update(frozen=frozen,uniform=None,
                 transfer=(cfg.other(task),'online','online','both'),
                 transfer_lora=(cfg.other(task),'online',None,'mask'),
                 aligned=(task,'online','online','ones'),
                 onlyflip=(task,'online','online','flip'),
                 onlysurface=(task,'online','online','surface'))
    return z

def path_for(root,task,rep,tag):
    loc=cfg.folders(root,task,rep)
    if tag in cfg.SHARED:return loc/tag/'adapter.npz'
    if tag in ('r03','r06'):return loc/'online'/('step'+tag[1:]+'.npz')
    if tag in ('fresh2','gpu2','cache2'):return loc/tag/'step02.npz'
    return loc/tag/f'step{cfg.STEPS:02}.npz'

def draw_dir(root,t,r,phase):return cfg.folders(root,t,r)/('draw_'+phase)

def configure(w,root,rep,sp):
    origin,tag,head,component=sp
    w.reset(cfg.seed(origin,rep))
    src=cfg.folders(root,origin,rep)
    h=None;weight=None;hp=None
    if tag!='base':
        p=path_for(root,origin,rep,tag)
        assert is_complete(p.parent)
        z=arrays(p)
        w.restore({k:z[k] for k in w.adapt})
        weight=sha(p)
    if head:
        p=path_for(root,origin,rep,'online' if head=='shuffle' else head)
        assert is_complete(p.parent)
        hp=sha(p)
        z=arrays(p)
        h=Head.from_state(z)
        if head=='shuffle':
            h=replay_head(read(src/'online'/'history.json.gz'),z['obs'],'shuffle')
        h.component=component
    return h,dict(source=origin,adapter=tag,head=head,component=component,
                  state=adapt_id(w),weights=weight,head_file=hp)
def pairs(record):
    if record['arm']=='uniform':
        return uniform(record['seed'],record['n'])
    return list(zip(*[[r['code'] for r in record['rows'] if r['role']==k] for k in (0,1)]))
def generate(root,model,tasks,phase='source',begin=0,end=cfg.REPS):
    check(root,'draw_'+phase+'_'+'_'.join(tasks),model)
    w=load_writer(model)
    for task in tasks:
        for r in range(begin,end):
            loc=draw_dir(root,task,r,phase)
            if is_complete(loc):continue
            start=time.perf_counter()
            catalog=specs(task,phase)
            with telemetry(loc/'power.json'):
                for arm,sp in catalog.items():
                    state=dict(task=task,rep=r,arm=arm,n=cfg.DRAWS,seed=cfg.drawseed(task,r),settings=sp)
                    if sp:
                        h,info=configure(w,root,r,sp)
                        tick=time.perf_counter()
                        samples=w.generate(task,cfg.DRAWS,state['seed'],h)
                        state.update(rows=samples,info=info,elapsed_s=time.perf_counter()-tick)
                    write(loc/(arm+'.json.gz'),state)
            done(loc)
            print('DRAWS',phase,task,r,len(catalog),'by',cfg.DRAWS,'seconds',round(time.perf_counter()-start,1),flush=True)
def get_arms(root,task,r,phases=None):
    if phases is None:phases=('zero','source','few') if task=='pack' else ('source',)
    data={}
    for phase in phases:
        loc=draw_dir(root,task,r,phase)
        assert is_complete(loc),loc
        for name,sp in specs(task,phase).items():
            x=read(loc/(name+'.json.gz'))
            assert x['task']==task and x['rep']==r and x['arm']==name and x['n']==cfg.DRAWS and x['seed']==cfg.drawseed(task,r)
            if name!='uniform':
                assert list(sp)==x['settings']
                audit_rows(x['rows'],x['seed'],x['n'])
                y=x['info']
                for t,k in [(sp[1],'weights'),(sp[2],'head_file')]:
                    if t is None or t=='base':assert y[k] is None
                    else:assert sha(path_for(root,sp[0],r,'online' if t=='shuffle' else t))==y[k]
            assert name not in data
            data[name]=pairs(x)
    return data
