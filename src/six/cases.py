"""Deterministic examples and process accounting. Order is repetition, round, row, column."""
from collections import Counter
from itertools import product
from pathlib import Path
import numpy as np
from . import splits as cfg
from .io import arrays,read
from .bench import utility

def point(stat,i,j):
    y=stat[:,i,j]
    return dict(position=[int(i),int(j)],relative=y[:,0].tolist(),movement=y[:,5].tolist(),
                bound=y[:,2].tolist(),bad=y[:,3].tolist(),worst=y[:,4].tolist(),
                penalized=utility(y).tolist(),by_scene=y[:,6:].tolist(),
                mean=float(y[:,0].mean()),mean_utility=float(utility(y).mean()))
def decision(s,i,j):
    p=point(s,i,j)
    if max(p['bound'])>1.+1.e-10:return 'budget'
    if p['mean']>=s[:,0,0,0].mean()-1.e-8:return 'cost'
    if p['mean_utility']>=utility(s[:,0,0]).mean()-1.e-8:return 'penalty'
    return 'eligible'

def cases(root,t,complete=False):
    c=Counter();stories={};source=Counter()
    inspections=[]
    origins=[]
    def component(i):
        return 'parent' if not i else 'sample' if i<=cfg.WIDTH else 'fold'
    for r in range(cfg.REPS):
        x=read(cfg.folders(root,t,r)/'online'/'history.json.gz')
        new=arrays(Path(root)/t/'diagnosis_test'/f'r{r:02}.npz') if complete else None
        for j,h in enumerate(x['history']):
            accepted=h['child']!=h['parent']
            i,k=h['selected'];s=np.asarray(h['stats'])
            loss=utility(s)
            def base():
                return dict(task=t,rep=r,round=j+1,reason=h['idea']['raw'],field=h['idea']['field'],
                     before=h['before'],after=h['after'],next_inputs=h['summary'],
                     parent=h['parent'],child=h['child'],origin=point(s,0,0),chosen=point(s,i,k),
                     train=len(h['train']),gradient=h['gradient']['steps'],flips=len(h['flip']))
            def alternative(key,a,b):
                if key in stories:return
                q=base();q.update(alternative=point(s,a,b),alternative_code=[h['grid'][0][a],h['grid'][1][b]],
                                   gate=decision(s,a,b))
                stories[key]=q
            both=bool(np.all(s[:,i,k,0]<s[:,0,0,0]-1.e-8) and np.all(loss[:,i,k]<loss[:,0,0]-1.e-8))
            if not accepted:
                c['stalled']+=1
                if 'stall' not in stories:stories['stall']=base()
            else:
                c['adopted']+=1
                key=component(i)+'_'+component(k)
                source[key]+=1
                c['fully_confirmed']+=int(both)
                c['program_uses_fold']+=int('fold' in key)
                if 'accepted' not in stories:stories['accepted']=base()
                if not both and 'mixed' not in stories:stories['mixed']=base()
            if h['evidence']['cross'] and 'cross' not in stories:
                gap,a,b,ii,jj,role=h['evidence']['cross'][0]
                q=base();q.update(margin=gap,role=role,priorities=[h['grid'][0][x] for x in [a,b]],
                    margins=[h['grid'][1][x] for x in [ii,jj]],cells=[[point(s,v,w) for w in [ii,jj]] for v in [a,b]])
                stories['cross']=q
            # Row-major first unselected non-parent, then actual failures by cause.
            delta=s[:,:,:,0].mean(0)-s[:,0,0,0].mean()
            obj=loss.mean(0)-loss[:,0,0].mean()
            mask=s[...,2].max(0)>1.+1.e-10
            groups={'budget':mask,'expensive':(~mask)&(delta>=-1.e-8),'penalized':(~mask)&(delta< -1.e-8)&(obj>=-1.e-8),
                   'competitive':(~mask)&(delta< -1.e-8)&(obj< -1.e-8)}
            for name,filter0 in groups.items():
                filt=filter0.copy()
                filt[0,0]=False;filt[i,k]=False
                c['rejected_'+name]+=int(filt.sum())
                if filt.any() and name not in stories:
                    a,b=map(int,np.argwhere(filt)[0]);alternative(name,a,b)
            a,b=next((v,w) for v,w in product(range(s.shape[1]),range(s.shape[2])) if (v,w) not in ((0,0),(i,k)))
            alternative('rejected',a,b)
            if new:
                old,child,denied=[point(new['replay'][j][:,:,None,:],a0,0) for a0 in range(3)]
                for key,w in stories.items():
                    if w['rep']==r and w['round']==j+1:
                        w['held']=dict(parent=old,selected=child,first_rejected=denied)
                if accepted and child['mean']>old['mean']+1.e-8 and 'failed_followup' not in stories:
                    stories['failed_followup']=dict(**base(),held=dict(parent=old,selected=child,first_rejected=denied))
                if accepted and child['mean']<old['mean']-1.e-8 and 'replicated' not in stories:
                    stories['replicated']=dict(**base(),held=dict(parent=old,selected=child,first_rejected=denied))
                if accepted:
                    label= 'both' if both else 'mixed'
                    c[label+'_external_win']+=int(child['mean']<old['mean']-1.e-8)
                    c[label+'_external_loss']+=int(child['mean']>old['mean']+1.e-8)
            inspections.append([s[:,0,0,0].mean(),s[:,i,k,0].mean(),len(h['train']),int(accepted)])
    assert c['adopted']+c['stalled']==cfg.REPS*cfg.STEPS
    assert sum(v for k,v in c.items() if k.startswith('rejected_'))+c['adopted']==cfg.REPS*cfg.STEPS*((2*cfg.WIDTH+1)**2-1)
    mat=np.array(inspections).reshape(cfg.REPS,cfg.STEPS,-1)
    return dict(counts=dict(c),origin=dict(source),story=stories,trajectory=mat.tolist())
