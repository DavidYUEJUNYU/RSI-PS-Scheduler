"""Paired inference. Never count trajectories or candidate expressions as independent model fits."""
import numpy as np
from functools import lru_cache
from collections import defaultdict
from pathlib import Path
import csv,math
from . import splits as cfg
from .io import arrays,read,write
from .evaluation import result
B=12000
@lru_cache(None)
def signs(n):
    assert n<=18
    a=np.arange(1<<n,dtype=np.uint32)[:,None]
    return 1.-2.*((a>>np.arange(n))&1)
def exact(d):
    z=np.asarray(d,dtype=float)
    assert z.ndim==1 and np.isfinite(z).all()
    tol=1e-12*max(1.,np.abs(z).sum())
    return float((np.abs(signs(len(z))@z)>=abs(z.sum())-tol).mean())
def holm(p):
    ix=np.argsort(np.asarray(p),kind='stable')
    out=np.empty(len(p))
    bound=0.
    for k,i in enumerate(ix):
        bound=max(bound,min(1.,float(p[i])*(len(p)-k)))
        out[i]=bound
    return out.tolist()
@lru_cache(12)
def bootstrap(n,offset=0):
    rng=np.random.default_rng(67119+offset)
    draw=rng.integers(n,size=(B,n))
    return np.stack([(draw==i).sum(1)/n for i in range(n)],axis=1)
def range95(x):return np.percentile(x,[2.5,97.5]).tolist()
def mean_ci(x):
    v=np.asarray(x,float)
    return [float(v.mean()),*range95(bootstrap(len(v))@v)]
def contrast(a,b,inc=False,both=False):
    """a = method, b = comparator. inc for accuracy pp gained, else cost % saved."""
    a,b=np.asarray(a,float),np.asarray(b,float)
    assert a.shape==b.shape and a.ndim in (1,2)
    x=a if a.ndim==1 else a.mean(1)
    y=b if b.ndim==1 else b.mean(1)
    n=len(x)
    d=x-y if inc else y-x
    def effect(u,v):return 100.*(u-v) if inc else 100.*(1.-u/v)
    Z=bootstrap(n)
    delta=effect(Z@x,Z@y)
    ci=range95(delta)
    summary=dict(effect=float(effect(x.mean(),y.mean())),ci=ci,n=n,
                 positive=int((d>1e-12).sum()),ties=int((np.abs(d)<=1e-12).sum()),
                 p=exact(d),absolute=float(d.mean()),sd=float(d.std(ddof=1)),
                 paired=d.tolist(),worst=float(np.min(effect(x,y))),best=float(np.max(effect(x,y))))
    if both and a.ndim==2:
        rng=np.random.default_rng(350003)
        rep=[]
        for start in range(0,B,500):
            S=rng.multinomial(a.shape[1],np.full(a.shape[1],1./a.shape[1]),size=500)/a.shape[1]
            va=(Z[start:start+500]@a*S).sum(1)
            vb=(Z[start:start+500]@b*S).sum(1)
            rep.extend(effect(va,vb).tolist())
        summary['both_ci']=range95(rep)
    return summary
def write_csv(path,rows):
    path=Path(path)
    rows=list(rows)
    if not rows:return
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        keys=list(dict.fromkeys(k for r in rows for k in r))
        stream=csv.DictWriter(f,fieldnames=keys)
        stream.writeheader();stream.writerows(rows)
def fields(c):
    d={k:v for k,v in c.items() if k not in ('ci','both_ci','paired')}
    d.update(lo=c['ci'][0],hi=c['ci'][1])
    if 'both_ci' in c:d.update(pairlo=c['both_ci'][0],pairhi=c['both_ci'][1])
    return d

def source_metrics(root,t):
    # Keep program tables available for secondary analyses without bloating the JSON.
    d,dx,db=result(root,t,True,fields={'raw','stats'})
    a,ax,_=result(root,t,False,fields={'seed_cost','stats'})
    raw=d['raw'];ref=d['ref']
    curves={};matrix={};reports={}
    for name,ix in ax.items():
        data=a['seed_cost'][ix] # training repeats x draws x scenario-matched seeds x columns
        q=data.mean(1)
        matrix['raw_'+name]=q[:,:,0]
        effect=contrast(q[:,:,0],np.broadcast_to(a['ref'][:4,:,0].mean(0),q[:,:,0].shape))
        reports['raw_'+name]=dict(cost=float(q[:,:,0].mean()),saving=effect['effect'],interval=effect['ci'],
            pooled=100.*float(1.-q[:,:,2].mean()/(a['ref'][:4,:,0]*a['ref'][:4,:,6]).sum(0).mean()),
            failure=float(q[:,:,1].mean()),draws=int(ix.shape[1]),
            distinct=float(np.mean([len(set(r)) for r in ix])),
            infeasible=int((a['stats'][ix][:,:,2]>1.+1.e-10).sum()))
        curves[name]={}
        for k in (1,4,12,32):
            v=data[:,:k,:,0].mean(2)
            curves[name][str(k)]=dict(mean=float(v.mean()),max=float(v.max()),min=float(v.min()),
                   unique_avg=float(np.mean([len(set(row[:k])) for row in ix])))
    n={'gpu':5,'cache':1,'pack':0}[t]
    tol=np.array({'gpu':[50.,.005,.005,.005,.005],'cache':[.01],'pack':[]}[t])
    for name,ix in dx.items():
        z=raw[ix] # repetition x scenario x seed x metric
        m=z[:,:4,:,0].mean(1)
        matrix[name]=m
        comp=contrast(m,np.broadcast_to(ref[:4,:,0].mean(0),m.shape))
        used=(z[...,1:n+1]-ref[...,1:n+1])/tol if n else np.zeros(z.shape[:3]+(1,))
        fail=used.max(3)>1.+1.e-10
        mean_used=used.mean(axis=(0,2))
        total=(z[...,0]*z[...,6]).sum((0,2))
        pooled=total[:4].sum()/((ref[:4,:,0]*ref[:4,:,6]).sum()*len(ix))
        reports[name]=dict(cost=float(m.mean()),saving=comp['effect'],interval=comp['ci'],pooled=float(100*(1.-pooled)),
           failure=float(fail[:,:4].mean()),counts=fail.sum((0,2)).tolist(),n=int(len(ix)*z.shape[2]),
           maximum=used.max(axis=(0,2)).tolist(),mean_used=mean_used.tolist(),scene_saving=(100*(1.-z[...,0].mean((0,2))/ref[:,:,0].mean(1))).tolist(),
           scenes=z.mean((0,2)).tolist(),limit_over=(used>1.+1e-10).sum((0,2)).tolist(),
           fallback=int(sum(d['ids'][i]==0 for i in ix)),unique=len(set(ix.tolist())),
           failed_models=int((used[:,:4].mean(2).max((1,2))>1.+1e-10).sum()),
           prim_ok=bool(np.all(mean_used[:4]<=1.+1.e-10)))
    groups={}
    for title,method,other in [('direct','raw_online','raw_frozen'),('picked','online_12','frozen_12'),
            ('raw_lora','raw_lora','raw_frozen'),('head_only','raw_head','raw_frozen'),('team','raw_online','raw_lora'),
            ('vs_head','raw_online','raw_head'),('vs_random','raw_online','raw_random'),
            ('vs_offline','raw_online','raw_offline'),('vs_plain','raw_online','raw_pooled'),
            ('vs_nodiag','raw_online','raw_nodiag'),('vs_live','raw_online','raw_stable'),
            ('vs_mask','raw_online','raw_masked'),('vs_shuffle','raw_online','raw_shuffle'),
            ('vs_rand_lora','raw_lora','raw_random_lora'),
            ('vs_offline_lora','raw_lora','raw_offline_lora'),
            ('vs_pooled_lora','raw_lora','raw_pooled_lora'),
            ('vs_expert','online_12','expert'),('vs_uniform','online_12','uniform_12'),
            ('vs_base','online_12','base'),('vs_v5','online_12','v5'),
            ('vs_v5mod','online_12','v5_new'),('engine_v5','v5_new','v5'),
            ('search_frozen','search_online','search_prompt'),('search_uniform','search_online','search_urn'),
            ('search_blind','search_online','search_blind'),('search_no_condition','search_online','search_stable'),
            ('search_no_diag','search_online','search_nodiag'),('end_vs_start','end_online','start'),
            ('cross','raw_transfer','raw_frozen'),('cross_lora','raw_transfer_lora','raw_frozen'),
            ('cross_picked','transfer_12','frozen_12'),('vs_hand','online_12','hand'),
            ('vs_align','raw_online','raw_aligned'),('vs_surface','raw_online','raw_onlysurface'),
            ('vs_flip','raw_online','raw_onlyflip')]:
        if method not in matrix or other not in matrix:continue
        groups[title]=dict(method=method,reference=other,
                **contrast(matrix[method],matrix[other],both=title in ('direct','picked','vs_expert','vs_base','vs_v5')))
    for k in (1,4,12):
        m='online_'+str(k)
        for other in ('frozen','uniform','masked','lora','head','random','offline','pooled','stable','nodiag'):
            b=other+'_'+str(k)
            groups['budget_'+str(k)+'_'+other]=dict(method=m,reference=b,**contrast(matrix[m],matrix[b]))
    for m in ('r03','r06','online'):
        for b in ('frozen','r03','r06'):
            if m==b:continue
            groups['epoch_'+m+'_'+b]=dict(method='raw_'+m,reference='raw_'+b,**contrast(matrix['raw_'+m],matrix['raw_'+b]))
    if t=='pack':
        for source in ('gpu','cache'):
            for arm,refarm in [('from_'+source,'frozen'),('lora_'+source,'frozen'),(source+'2','fresh2')]:
                for prefix,suffix in [('raw_',''),('','_12')]:
                    a0,b0=prefix+arm+suffix,prefix+refarm+suffix
                    groups[a0]=dict(method=a0,reference=b0,**contrast(matrix[a0],matrix[b0],both=True))
    return dict(metrics=reports,contrast=groups,curves=curves,scene_names=d['scenes'].tolist())

def interaction(root,t):
    from .challenge import METHODS,NGRIDS
    area=Path(root)/t
    names=arrays(area/'odds'/'scores.npz')['methods'].tolist()
    rows=[]
    for g in range(NGRIDS):
        d=arrays(area/'rectangles'/f'block{g}.npz')
        for k in (0,1):
            rows.append(dict(grid=g,role=k,count=len(d['pairs'+str(k)]),
                 score=d['value'+str(k)],odds=d['odds'+str(k)],text=d['text'+str(k)]))
    source={}
    for key,labels in [('score',METHODS),('odds',names)]:
        mat=np.stack([r[key] for r in rows])
        pooled=mat.mean(0)
        joint={name:dict(avg=pooled[:,j].mean(0).tolist(),role=mat[:, :,j].reshape(NGRIDS,2,cfg.REPS,4).mean((0,2)).tolist(),
                       rep=pooled[:,j,0].tolist(),interval=mean_ci(pooled[:,j,0])[1:])
               for j,name in enumerate(labels)}
        acc=pooled[:,:,0]
        relative={name:contrast(acc[:,0],acc[:,j],inc=True) for j,name in enumerate(labels) if j}
        source[key]=dict(detail=joint,comparisons=relative)
    source['text']=np.mean([r['text'] for r in rows],0).tolist()
    source['counts']=[r['count'] for r in rows]
    source['count']=sum(source['counts'])
    return source
def ablation(root,t):
    loc=Path(root)/t/'components'
    d=arrays(loc/'components.npz')
    out={}
    ref=d['ref']
    for i,name in enumerate(d['names'].tolist()):
        z=d['raw'][i]
        pooled=(z[:,:4,:,0]*z[:,:4,:,6]).mean()/(ref[:4,:,0]*ref[:4,:,6]).mean()
        a=z[:,:4,:,0].mean(1)
        w=contrast(d['raw'][0,:,:4,:,0].mean(1),a)
        tol=np.array([50.,.005,.005,.005,.005] if t=='gpu' else [.01])
        ratios=(z[...,1:len(tol)+1]-ref[...,1:len(tol)+1])/tol
        out[name]=dict(cost=float(a.mean()),saving=float(100*(1.-a.mean()/ref[:4,:,0].mean())),
               pooled=float(100*(1-pooled)),vs_full=w,
               override=float((d['actions'][i]!=d['actions'][0]).mean()),
               counts=(ratios.max(-1)>1.+1.e-10).sum((0,2)).tolist(),
               max_avg=ratios.mean((0,2)).max(1).tolist(),
               worst=float(ratios[:,:4].max()),changes=z[:,:4,:,7:].mean((0,1,2)).tolist(),
               scene_saving=(100*(1.-z[...,0].mean((0,2))/ref[:,:,0].mean(1))).tolist())
    if t=='gpu':
        z=arrays(loc/'thresholds.npz')
        for j,key in enumerate(['graded','uniform']):
            cost=z['energy'][1:,:4,:,j]
            delay=z['tt'][1:,:4,:,j]-z['tt'][0,:4,:,j]
            risk=z['risk'][1:,:,: ,j]-z['risk'][0,:,:,j]
            out[key]=dict(saving=float(100*(1-cost.mean()/z['energy'][0,:4,:,j].mean())),
                tt_mean=float(delay.mean()),tt_max=float(delay.max()),
                effect=contrast(z['energy'][1:,:4,:,0].mean(1),cost.mean(1)),
                alternate_groups={name:dict(maximum=risk[:,:4,:,:, :].mean((0,2))[:,k].max(0).tolist(),
                       dominant=int((risk[:,:4,:,k].max(-1)>.005+1.e-10).sum()),
                       per_scene=risk[:,:4,:,k].mean((0,2)).tolist()) for k,name in enumerate(z['names'].tolist())},
                different=float(z['different'][1:,:4].mean()))
    return out
def public(root,t):
    path=Path(root)/t/'public'
    p=arrays(path/'test.npz')
    rows={}
    q=np.searchsorted(p['ids'],p['index'])
    names=p['names'].tolist()
    if t=='gpu':
        for i,sc in enumerate(p['scenes'].tolist()):
            data=p['raw'][i].transpose(1,0,2)
            ref=data[q[:,names.index('base')]]
            z={}
            for j,a in enumerate(names):
                raw=data[q[:,j]]
                diff=(raw[:,:,1:6]-ref[:,:,1:6])/[50.,.005,.005,.005,.005]
                z[a]=dict(cost=float(raw[:,:,0].mean()),saving=contrast(raw[:,:,0],ref[:,:,0]),
                        failure=float((diff.max(-1)>1.+1e-10).mean()),failed=int((diff.max(-1)>1.+1e-10).sum()),
                        risk_pp=(diff[:,:,1:].mean((0,1))*.5).tolist(),tt=float(diff[:,:,0].mean()*50),
                        change_max=diff.max((0,1)).tolist(),max_avg=float(diff.mean((0,1)).max()))
            rows[sc]=z
        rows['transform']=read(path/'meta.json')['input']
    else:
        for sc in ['OR3','Weibull5k']:
            mask=p['scenes']==sc
            data=p['raw'][mask].T
            ref=data[q[:,names.index('base')]]
            v=np.broadcast_to(data[-1],ref.shape)
            lb=p['lower'][mask]
            z={'lower':float(lb.mean()),'bestfit':float(ref.mean()),'funsearch':float(v.mean()),'n':int(mask.sum()),'methods':{}}
            for j,a in enumerate(names):
                x=data[q[:,j]]
                z['methods'][a]=dict(cost=float(x.mean()),delta=float((x-ref).mean()),
                   gap=float(100*(x.mean()/lb.mean()-1.)),v_public=float((x-v).mean()),
                   vs_bestfit=contrast(x,ref,both=True),vs_funsearch=contrast(x,v,both=True),
                   wins=int((x<v).sum()),ties=int((x==v).sum()),samples=x.mean(0).tolist())
            rows[sc]=z
    return rows

def process(root,task):
    logs=[];evidence=defaultdict(list)
    for r in range(cfg.REPS):
        rep=cfg.folders(root,task,r)
        for a in cfg.LIVE+cfg.SHARED:
            d=rep/a
            x=read(d/'history.json.gz')
            effort=read(d/'effort.json');m=read(d/'power.json')
            evidence[a].append([m['elapsed'],m['estimated_J'],effort['updates'],effort['uncached_panel_runs'],
                      effort['vram_peak_mib'],effort.get('probe_episodes',0)])
            if a not in cfg.LIVE:continue
            for row in x['history']:
                stats=np.array(row['stats'])
                i,j=row['selected'];new=stats[:,i,j];prev=stats[:,0,0]
                opt=stats[...,0].mean(0)
                fail=(stats[...,2]>1.+1e-10).any(0)
                nxt=[row['grid'][0][i],row['grid'][1][j]]
                before=row['parent']
                behavior=np.array(row['behavior'],dtype=np.uint64)
                logs.append(dict(domain=task,rep=r,arm=a,step=row['step'],rank=i,gate=j,
                     accepted=int(nxt!=before),input_saving=100*(1-prev[:,0].mean()),
                     output_saving=100*(1-new[:,0].mean()),selected_cost=new[:,0].mean(),
                     switch_fraction=new[:,5].mean(),old_fraction=prev[:,5].mean(),
                     changed=int((behavior[:,i,j]!=behavior[:,0,0]).any()),cheaper_but_failed=int(((opt<opt[0,0]-1e-8)&fail).sum()),
                     failed=int(fail.sum()),trace_distinct=np.unique(behavior.transpose(1,2,0,3).reshape(-1,2),axis=0).shape[0],
                     stable=len(row['evidence']['stable']),cross=len(row['evidence']['cross']),
                     opposite=sum(row['evidence']['disagree']),update=row['gradient'].get('steps',0),
                     optimizer_pairs=len(row['train']),init=before[0],last=nxt[0],condition=nxt[1]))
    run={}
    for a in cfg.LIVE:
        d=[r for r in logs if r['arm']==a]
        entries=[sum(row[k] for row in d) for k in ('accepted','changed','failed','cheaper_but_failed','stable','cross','opposite','update','optimizer_pairs')]
        avg=lambda name:np.asarray([q[name] for q in d]).reshape(cfg.REPS,cfg.STEPS).mean(0).tolist()
        run[a]=dict(zip(('accept','behavior','failed','cheaper_failed','stable','cross','disagree','steps','used'),map(int,entries)))
        run[a].update(first=avg('input_saving')[0],round_gain=avg('output_saving'),unique=avg('trace_distinct'),accepted=avg('accepted'))
    power={k:dict(seconds=float(np.sum(v,axis=0)[0]),estimated_J=float(np.sum(v,axis=0)[1]),
             steps=int(np.sum(v,axis=0)[2]),distinct=int(np.sum(v,axis=0)[3]),
             peak=float(np.max(v,axis=0)[4]),probe=int(np.sum(v,axis=0)[5])) for k,v in evidence.items()}
    return dict(loop=run,power=power),logs

def hardware(root):
    from .silicon import board_data,METHODS,SCENES
    values=board_data(root)
    result0={}
    for i,a in enumerate(METHODS):
        v=values[:,:,i]
        items=dict(integral=float(v[...,0].mean()),counter=float(v[...,1].mean()),time=float(v[...,2].mean()),
                   tokens=int(v[...,3].sum()),calls=int(v[...,4].sum()),overpad=float(v[...,6].sum()/v[...,5].sum()-1),
                   token_agreement=float((v[...,7]*v[...,3]).sum()/v[...,3].sum()),tdp=float(v[...,8].max()),
                   vram=float(v[...,9].max()),integrated_total=float((v[...,0]*v[...,3]).sum()/1000),
                   series=v.mean(0).tolist())
        if not np.isfinite(items['counter']):items['counter']=None
        items['series']=[[value if np.isfinite(value) else None for value in row] for row in items['series']]
        for j,b in enumerate(METHODS):
            ref=values[:,:,j]
            for label,m in [('energy',0),('counter',1),('time',2),('count',4),('predicted',11)]:
                good=np.all(np.isfinite(v[...,m])&np.isfinite(ref[...,m]),axis=1)
                items[label+'_'+b]=contrast(v[good,:,m],ref[good,:,m]) if good.sum()>1 else None
            items['pooled_'+b]=contrast(v[...,0]*v[...,3],ref[...,0]*ref[...,3])
            items['scene_'+b]={name:contrast(v[:,k,0],ref[:,k,0]) for k,name in enumerate(SCENES)}
        result0[a]=items
    return result0

def overview(root,out,tasks,extras=False):
    root,out=Path(root),Path(out)
    out.mkdir(parents=True,exist_ok=True)
    raw={};tests=[];groups=[];cost=[];logs=[]
    for t in tasks:
        z=source_metrics(root,t)
        from .repair import repair
        from .cases import cases
        z['cases']=cases(root,t,extras)
        z['mechanism']=interaction(root,t)
        z['repair']=repair(root,t)
        z['training'],rows=process(root,t);logs.extend(rows)
        for k,q in z['contrast'].items():groups.append(dict(task=t,contrast=k,**fields(q)))
        for k,q in z['metrics'].items():
            cost.append(dict(task=t,method=k,**{s:v for s,v in q.items() if not isinstance(v,(list,dict))}))
        if t!='pack':
            z['ablation']=ablation(root,t)
            for name in ('direct','picked','conditional'):
                stat=z['mechanism']['score']['comparisons']['shuffle'] if name=='conditional' else z['contrast'][name]
                tests.append(dict(task=t,test=name,**fields(stat)))
        if t!='cache':z['external']=public(root,t)
        if extras:
            from .diagnostic import digest
            z['diagnosis']=digest(root,t)
            if t=='gpu':
                from .metrology import meter_report
                z['hardware']=hardware(root)
                z['meter']=meter_report(root)
                write_csv(out/'hardware.csv',z['meter']['windows'])
        raw[t]=z
    if len(tests)==6:
        for row,p in zip(tests,holm([q['p'] for q in tests])):row.update(holm=p)
    raw['primary']=tests
    write(out/'results.json',raw)
    for name,data in [('claims',tests),('groups',groups),('cost',cost),('rounds',logs)]:
        write_csv(out/(name+'.csv'),data)
    for q in tests:
        print(q['task'],q['test'],np.round([q['effect'],q['lo'],q['hi'],q.get('holm',q['p'])],6))
    return raw
