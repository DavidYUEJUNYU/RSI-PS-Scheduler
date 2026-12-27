"""Frozen comparisons; one resampling unit is one shared workload seed."""
from collections import Counter
from statistics import mean
from .credit import (REFERENCE, ARMS, STEPS, REPS, BASE, INIT, SCENES, SPLITS, TYPES, K,
                     load, dump, save_csv, idof, canon, attempt, mix, check_codes, assert_same,
                     PROBE, GUIDE, queries, checked_adapter, np)
from .benchmark import paired
from .experiment import feasible

def history(sources,out):
    stats={};rounds=[];pairs=[];swaps=[];cells=[]
    for mode,d in sources.items():
        for arm in ARMS:
            key=mode+'_'+arm
            counter=Counter()
            for r in range(REPS):
                for step in range(1,STEPS+1):
                    row=load(d/'rounds'/f'{arm}_{r}_{step}.json')
                    info=dict(method=key,rep=r,step=step)
                    tr=row['training']
                    x=row['feedback']
                    vals={k:sum('line' in v for v in row['parsed'][k][1:]) for k in TYPES}
                    upd=row['before']!=row['after']
                    n=len(row['preference'])
                    counter.update(**vals,updates=int(upd),pairs=n,cells=len(row['matrix']),
                                   accepts=int(row['leader']!=row['parent']),fail=x['violations'])
                    rounds.append(dict(**info,seed=row['seed'],before=row['before'],after=row['after'],
                                parent=idof(row['parent']),leader=idof(row['leader']),updates=int(upd),pairs=n,
                                cells=x['valid'],fail=x['violations'],**vals,**x['winner']))
                    for v in row['matrix']:cells.append(dict(**info,**v))
                    for s in row['interventions']:
                        counter[s['reason']]+=1
                        swaps.append(dict(**info,**{k:s[k] for k in ('kind','left','right','reason','support')},
                                           partners=canon(s['partners']),signs=canon(s['signs'])))
                    for z,(p,a,b) in enumerate(zip(row['preference'],tr['start'],tr['finish'])):
                        start=a[0]-a[1];finish=b[0]-b[1]
                        counter['improved']+=int(finish>start)
                        partner=next(v for v in row['interventions'] if v['kind']==p['kind'] and
                             {v['left'],v['right']}=={p['positive'],p['negative']})
                        consistent=partner.get('win')==p['positive']
                        counter['consistent']+=int(consistent)
                        pairs.append(dict(**info,**p,start=start,end=finish,delta=finish-start,
                                        reason=partner['reason'],consistent=consistent))
            stats[key]=dict(counter)
    for f,rows in [('steps',rounds),('comparisons',swaps),('pairs',pairs),('cells',cells)]:
        if rows:save_csv(out/(f+'.csv'),rows)
    dump(out/'history.json',stats)

def versions(sources):
    older=load(REFERENCE/'results'/'versions.json')
    result={k:older[k] for k in ('base','old_rsi','feedback','anchor','quadratic','grid')}
    result.update(load(REFERENCE/'repair'/'frozen.json'))
    for mode,d in sources.items():
        sel=load(d/'frozen.json')
        for arm in ARMS:
            result[mode+'_'+arm]=[x['winner'] for x in sel if x['arm']==arm]
            if len(result[mode+'_'+arm])!=REPS:raise ValueError('reps')
    return result

def compare(sources,j,out):
    ver=versions(sources)
    dump(out/'versions.json',ver)
    traces=[];stats={};detail=[]
    scenes=SCENES+['flash']
    for method,ps in ver.items():
        tests=[]
        for r,p in enumerate(ps):
            a=j.assess(p,'hold')
            b=j.assess(p,'hold',['shift'])
            c=j.assess(p,'hold',['flash'])
            info=dict(method=method,rep=r,version=idof(p))
            detail.append(dict(**info,main=a,shift=b,flash=c))
            flags=0
            for seed in SPLITS['hold']:
                for scene in scenes:
                    x=j.trace(p,scene,seed);ref=j.trace(BASE,scene,seed)
                    v=dict(dv=100*max(i-k for i,k in zip(x['risk'],ref['risk'])),
                           dt=x['tt']-ref['tt'],complete=x['completed']==x['n'])
                    ok=feasible(v)
                    flags+=int(not ok and scene in scenes[:4])
                    traces.append(dict(**info,scene=scene,seed=seed,n=x['n'],completed=x['completed'],
                                  e=x['e'],tt=x['tt'],**{'risk'+str(i+1):k*100 for i,k in enumerate(x['risk'])},
                                  **v,ok=ok))
            tests.append(dict(**info,e=a['e'],ok=a['ok'],dv=a['dv'],dt=a['dt'],shift=b['ok'],flash=c['ok'],
                              flash_dt=c['dt'],bad=flags,anchor=p==INIT,base=p==BASE))
        seeds=[mean(j.trace(p,scene,i)['e'] for p in ps for scene in scenes[:4]) for i in SPLITS['hold']]
        passed=[x['e'] for x in tests if x['ok']]
        stats[method]=dict(n=len(ps),e=mean(seeds),ok=sum(x['ok'] for x in tests),bad=sum(x['bad'] for x in tests),
                           shift=sum(x['shift'] for x in tests),flash=sum(x['flash'] for x in tests),
                           dt=max(x['dt'] for x in tests),dv=max(x['dv'] for x in tests),
                           flash_dt=max(x['flash_dt'] for x in tests),
                           passing_e=mean(passed) if passed else None,seeds=seeds,runs=tests)
        print(method,round(mean(seeds),3),stats[method]['ok'],'of',len(ps),flush=True)
    for k,x in stats.items():
        x['vs']={name:paired(y['seeds'],x['seeds']) for name,y in stats.items()}
    dump(out/'summary.json',stats)
    dump(out/'cases.json',detail)
    save_csv(out/'test.csv',traces)

def policy_of(j,seq,i):
    p={k:attempt(j.model,INIT,seq[k][i]['raw'],k) for k in TYPES}
    if any('error' in x for x in p.values()):return None
    return mix(INIT,p['basis']['line'],p['guard']['line'])

def changes(a,b):
    check_codes(a);check_codes(b)
    return sum(x['raw']!=y['raw'] for k in TYPES for x,y in zip(a[k],b[k]))

def probes(sources,j,out):
    stats={};controls=[];raw=[]
    for mode,d in sources.items():
        inp=load(d/'audit.json')
        frozen=load(d/'frozen.json')
        if len(inp['steps'])!=REPS*STEPS*len(ARMS):raise ValueError('audit count')
        exp=[];initial={};used=set();byarm={a:Counter() for a in ARMS}
        for sel in frozen:
            arm=sel['arm'];r=sel['rep']
            for step in range(1,STEPS+1):
                name=f'{arm}_{r}_{step}.json'
                row=load(d/'rounds'/name)
                if step==1:initial[arm,r]=row['before']
                if row['before']!=initial[arm,r]:used.add(name)
                exp.append(dict(file=name,after=row['after'],generated=2*K+1,pairs=len(row['preference'])))
        assert_same(exp,inp['steps'],'audit path')
        numeric=load(d/'numeric.json')
        if [t['record'] for t in numeric]!=[t['file'] for t in exp]:raise ValueError('numerical audit order')
        for t,record in zip(numeric,exp):
            if not record['pairs'] and not t['exact']:raise ValueError('unexpected change to frozen model')
            if not (0<=t['relative_l2']<=.08 and .997<=t['cosine']<=1.0000001 and 0<=t['max_stat']<=.03):
                raise ValueError('check numerical differences')
        for v in inp['ablation']:
            row=load(d/'rounds'/v['record'])
            used.remove(v['record'])
            if row['seed']+1!=v['seed']:raise ValueError('seed')
            n=changes(row['batch'],v['off'])
            byarm[row['arm']].update(changed=n,total=2*K)
            controls.append(dict(method=mode+'_'+row['arm'],rep=row['rep'],step=row['step'],changed=n,total=2*K))
        if used:raise ValueError('missing counterfactuals')
        off={}
        if len(inp['probes'])!=len(frozen):raise ValueError('probe count')
        for v,sel in zip(inp['probes'],frozen):
            r=v['rep'];arm=v['arm'];counts=byarm[arm]
            if (arm,r,v['adapter'],v['seed'])!=(sel['arm'],sel['rep'],sel['adapter'],941000+r):
                raise ValueError('probe checkpoint')
            assert_same(v['queries'],queries(GUIDE+'\n'+PROBE+'\nWrite code.', 'Use the observed state only.'),'probe prompt')
            assert_same(v['off'],off.setdefault(r,v['off']),'same seed base')
            if arm=='fixed':assert_same(v['off'],v['on'],'negative control')
            counts.update(probe_text=changes(v['on'],v['off']),probe_total=2*K)
            for i in range(K):
                a,b=[policy_of(j,v[k],i) for k in ('on','off')]
                diff=den=0
                if a and b:
                    for sc in ('low','burst'):
                        aa=[];bb=[]
                        j.run(a,sc,800,aa);j.run(b,sc,800,bb)
                        if [x[:4] for x in aa]!=[x[:4] for x in bb]:raise ValueError('unequal streams')
                        diff+=sum(x[4]!=y[4] for x,y in zip(aa,bb));den+=len(aa)
                counts.update(on=int(bool(a)),off=int(bool(b)),both=int(bool(a and b)),changed_pairs=int(diff>0),
                              routed=diff,requests=den)
                raw.append(dict(method=mode+'_'+arm,rep=r,slot=i+1,on=idof(a) if a else '',off=idof(b) if b else '',
                                different=diff,total=den))
        stats.update({mode+'_'+a:dict(k) for a,k in byarm.items()})
    dump(out/'probe.json',stats)
    if controls:save_csv(out/'same_context.csv',controls)
    save_csv(out/'probe_routes.csv',raw)
