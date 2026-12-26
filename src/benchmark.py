"""Evaluation of frozen versions. No generation uses this module."""
import csv, json
from statistics import mean
from collections import Counter
import math
import numpy as np
from .experiment import load,dump,save_csv,idof,feasible
from .sim import BASE,FIXED,ALT,SCENES,ROOT
from .author import START
from .programs import readrows,Estimator,Judge,policy,FIELDS,SPLITS
from .revision import INIT,ARMS,prepare
from reproduce import same

def paired(ref,observed):
    a,b=map(np.asarray,(ref,observed))
    rng=np.random.default_rng(917)
    idx=rng.integers(0,len(a),size=(10000,len(a)))
    samples=100*(1-b[idx].mean(1)/a[idx].mean(1))
    return [float(100*(1-b.mean()/a.mean())),*np.percentile(samples,[2.5,97.5]).tolist()]

def quadratic(m):
    extras=[]
    for i,x in enumerate(FIELDS):
        for y in FIELDS[i:]:
            try:m.fit((x+' * '+y,))
            except ValueError:continue
            extras.append(x+' * '+y)
    return tuple(extras)

def group_versions(m,frozen):
    old=load(ROOT/'logs'/'freeze.json')
    qs=quadratic(m)
    groups=dict(base=[BASE],rr=['rr'],fixed=[FIXED],anchor=[INIT],quadratic=[policy(qs,START)])
    for a in ('rsi','random'):
        groups['old_'+a]=[x['chosen'] for x in old if x['arm']==a]
    for a in list(ARMS)+['grid']:
        groups[a]=[x['winner'] for x in frozen if x['arm']==a]
    groups['no_feature']=[policy((),p['score']) if 'score' in p else p for p in groups['feedback']]
    groups['no_score']=[policy(p['features'],START) if 'score' in p else p for p in groups['feedback']]
    return groups

def programs(records):
    rows=[]
    for z in sorted(records,key=lambda v:(v['arm'],v['rep'],v['step'])):
        for i,(v,b,s) in enumerate(zip(z['responses'],z['basis_trials'],z['program_trials'])):
            k=s.get('metrics',{})
            rows.append(dict(arm=z['arm'],rep=z['rep'],step=z['step'],slot=i+1,
                 idea=v['idea']['raw'].strip(),basis=v['basis']['raw'].strip(),feature_status=b['status'],
                 feature_error=b.get('error',''),probe_loss=b.get('loss',''),score=v['score']['raw'].strip(),
                 score_status=s['status'],score_error=s.get('error',''),candidate_e=k.get('e',''),
                 dv=k.get('dv',''),dt=k.get('dt',''),model_loss=z['probe_after']['loss'],
                 dev_e=z['dev']['e'],incumbent=idof(z['leader']),n_basis=len(z['features_after'])))
    return rows

def dispatch_diffs(j,groups):
    counts=[];pairs=[]
    for r,p in enumerate(groups['feedback']):
        for arm in ['anchor','no_feature','no_score','inherit','independent']:
            other=groups[arm][r if len(groups[arm])>1 else 0]
            for sc in SCENES[:4]:
                a,b=[],[]
                j.run(other,sc,300,a)
                j.run(p,sc,300,b)
                assert [u[:4] for u in a]==[u[:4] for u in b]
                n=sum(u[4]!=v[4] for u,v in zip(a,b))
                first=next((u[0] for u,v in zip(a,b) if u[4]!=v[4]),-1)
                counts.append(dict(rep=r,load=sc,seed=300,ref=arm,n=len(a),changes=n,first=first))
                if arm=='anchor' and sc=='low':
                    for u,v in zip(a,b):
                        pairs.append(dict(rep=r,request=u[0],ms=u[1],prompt=u[2],group=u[3],
                                          anchor=u[4],feedback=v[4]))
    return counts,pairs

def benchmark(src,out,frozen,records,replay):
    if replay:prepare(src,'audit',True)
    else:prepare(src,'audit',False)
    m=Estimator(src)
    j=Judge(m)
    g=group_versions(m,frozen)
    rows=[];variants=[];pred=[];reports={};summary={}
    for arm,versions in g.items():
        stats=[]
        for r,p in enumerate(versions):
            stats.append({})
            selected=next((v['predictor'] for v in frozen if v['arm']==arm and v['rep']==r and 'predictor' in v),None)
            if 'score' in p or selected is not None:
                for label,fs in [('route',p.get('features',None)),('shadow',selected)]:
                    if fs is None:continue
                    k=m.check(tuple(fs),'audit')
                    pred.append(dict(arm=arm,rep=r,stage=label,n=len(fs),probe=m.check(tuple(fs))['loss'],
                                     audit=k['loss'],gain=k['components'][0],delay=k['components'][1],harm=k['components'][2]))
            for sc in SCENES:
                for seed in SPLITS['test']:
                    v=j.trace(p,sc,seed)
                    b=j.trace(BASE,sc,seed)
                    dv=max(100*(x-y) for x,y in zip(v['risk'],b['risk']))
                    dt=v['tt']-b['tt']
                    row=dict(arm=arm,rep=r,version=idof(p),load=sc,seed=seed,
                             **{k:v[k] for k in ['n','completed','e','energy','tt','p95','busy','throughput']},
                             **{'risk'+str(i+1):q*100 for i,q in enumerate(v['risk'])},
                             dv=dv,dt=dt,fail=int(dv>.5+1e-10 or dt>50+1e-10))
                    rows.append(row)
                    stats[-1][sc,seed]=row
            for mode in ALT:
                q=j.assess(p,'test',mode=mode)
                shift=j.assess(p,'test',['shift'],mode)
                variants.append(dict(arm=arm,rep=r,version=idof(p),metric=mode,e=q['e'],dv=q['dv'],dt=q['dt'],
                        ok=int(q['ok']),tight=int(feasible(q,.25,25)),loose=int(feasible(q,1.,100)),
                        shift=int(shift['ok']),shift_dv=shift['dv'],shift_dt=shift['dt']))
        reports[arm]={}
        for name,scenes in [('main',SCENES[:4])]+[(sc,[sc]) for sc in SCENES]:
            v=[x for z in stats for (sc,i),x in z.items() if sc in scenes]
            avg={k:mean(x[k] for x in v) for k in ['e','tt','p95','busy','risk1','risk2','risk3','risk4']}
            avg['pooled']=1000*sum(x['energy'] for x in v)/(128*sum(x['n'] for x in v))
            avg['seeds']=[mean(z[sc,t]['e'] for z in stats for sc in scenes) for t in SPLITS['test']]
            avg['runs']=[mean(x['e'] for x in v if x['rep']==i) for i in range(len(versions))]
            avg['violations']=sum(x['fail'] for x in v)
            avg['total']=len(v)
            reports[arm][name]=avg
        print(arm,'evaluated',len(versions),'versions',flush=True)
    for arm,byload in reports.items():
        for key,v in byload.items():
            for ref,z in reports.items():
                v['vs_'+ref]=paired(z[key]['seeds'],v['seeds'])
        limits=[r for r in variants if r['arm']==arm and r['metric']=='main']
        summary[arm]=dict(n=len(limits),ok=sum(q['ok'] for q in limits),shift=sum(q['shift'] for q in limits),
                          worst_dv=max(q['dv'] for q in limits),worst_dt=max(q['dt'] for q in limits),
                          **byload['main'])
    attempts=programs(records)
    comparisons,pairs=dispatch_diffs(j,g)
    fit=[]
    for arm in ARMS:
        for r in range(3):
            runs=[z for z in records if z['arm']==arm and z['rep']==r]
            for t,z in enumerate(sorted(runs,key=lambda z:z['step']),1):
                f=tuple(z['features_after'])
                fit.append(dict(arm=arm,rep=r,step=t,n=len(f),probe=z['probe_after']['loss'],
                                audit=m.check(f,'audit')['loss'],dev_e=z['dev']['e'],leader=idof(z['leader'])))
    data=dict(test=rows,limits=variants,prediction=pred,programs=attempts,rounds=fit,
              dispatch=comparisons,pairs=pairs)
    for k,seq in data.items():save_csv(out/'results'/(k+'.csv'),seq)
    for k,d in dict(versions=g,summary=summary,scenes=reports).items():dump(out/'results'/(k+'.json'),d)
    if replay:
        for f in (src/'results').glob('*'):
            fn=load if f.suffix=='.json' else readrows
            if not same(fn(f),fn(out/'results'/f.name)):raise ValueError('Recomputed file differs: '+f.name)
        if len(list((src/'results').glob('*')))!=10:raise ValueError('Require 10 output files')
    print('PASS',len(attempts),'proposals;',len(rows),'test rows;',len(pred),'prediction evaluations')
