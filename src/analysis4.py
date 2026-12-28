"""Held-out evaluation and paired uncertainty. Never used by candidate training."""
import json
from pathlib import Path
from collections import Counter, defaultdict
import io,csv
from statistics import mean
import numpy as np

from .attribution import preferences,compare,summarize,contrasts
from .transfer import paths,ARMS,ROUNDS,REPS,INSPECT,TEST,compare_records,score
from .domains import evaluate,SCENARIOS,STRESS,START,MANUAL
from .experiment import canon,load,dump,save_csv,idof
from .sim import ROOT
from .credit import checked_adapter
from .learner import TYPES

def record(path,obj,verify):
    if verify or path.exists():compare_records(load(path),obj,path)
    else:dump(path,obj)
def report_csv(path,rows,verify):
    if verify or path.exists():
        with io.StringIO(newline='') as s:
            w=csv.DictWriter(s,fieldnames=list(rows[0]))
            w.writeheader();w.writerows(rows)
            s.seek(0)
            with path.open(newline='',encoding='utf-8') as f:
                if list(csv.DictReader(f))!=list(csv.DictReader(s)):
                    raise AssertionError(str(path))
    else:save_csv(path,rows)

def permutation(task,v):
    return dict(task=task,arm=v['arm'],rep=v['rep'],step=v['step'])
def read_all(out,task):
    for r in range(REPS):
        for arm in ARMS:
            for t in range(1,ROUNDS+1):
                yield load(paths(out,task,arm,r,t))
def training(out,task):
    stats={}
    for a in ARMS:
        new=Counter();changed=[];support=Counter()
        for r in range(REPS):
            h=None; parent=START[task];u=0
            for t in range(1,ROUNDS+1):
                v=load(paths(out,task,a,r,t))
                assert (a,r,t,task)==(v['arm'],v['rep'],v['step'],v['task'])
                assert list(parent)==v['parent']
                if h:assert v['before']==h
                else:checked_adapter(out/task,v['before'])
                h=v['after']; parent=v['leader']
                checked_adapter(out/task,h)
                assert (h!=v['before'])==bool(v['preference'])
                if v['preference']:
                    assert a!='fixed' and min(v['training']['grad_norm'])>0
                    new['updates']+=1;u+=1
                    new['inherited']+=int(t<ROUNDS)
                grid={(d['i'],d['j']):d for d in v['matrix']}
                ps=contrasts(grid)
                assert ps==v['contrasts']
                prefs=[dict(kind=TYPES[i],positive=b,negative=c) for i,b,c in preferences(grid,ps,a)]
                assert prefs==v['preference']
                new['accepted']+=int(parent!=v['parent'])
                new['generated']+=sum(len(z) for z in v['batch'].values())
                new['pairs']+=len(prefs)
                new['rounds']+=1;new['cells']+=len(grid)
                new['unique_paths']+=len({v['all']['sig'] for v in grid.values()})
                for p in ps:
                    support['total']+=1
                    support['repeat']+=int(any(p['duplicate']))
                    for rule in ('pooled','distinct','robust'):
                        support[rule+'_'+p[rule]]+=1
            changed.append(u)
        stats[a]=dict(metrics=dict(new),updates_by_rep=changed,support=dict(support))
    return stats

def measurement(job):
    t,p=job
    return score(t,p,INSPECT)

def audit_design(out,task):
    # The fixed group supplies the same observations to all four labelers.
    tasks={}
    for r in range(REPS):
        for t in range(1,ROUNDS+1):
            x=load(paths(out,task,'fixed',r,t))
            m={(v['i'],v['j']):v for v in x['matrix']}
            ps=contrasts(m)
            for scheme in ('whole','pooled','distinct','paired'):
                for axis,a,b in preferences(m,ps,scheme):
                    preferred=x['parsed'][axis][a]
                    rejected=x['parsed'][axis][b]
                    left={z for z in x['parsed'][1-axis] if z}
                    for shift in (1,2):
                        partner_rep=(r+shift)%REPS
                        other=load(paths(out,task,'fixed',partner_rep,t))
                        # Hold the complementary module fixed for both executions.
                        partner=other['parsed'][1-axis][1]
                        def make(z):return (partner,z) if axis==1 else (z,partner)
                        tasks[scheme,r,t,axis,shift]=(make(preferred),make(rejected),partner,partner not in left)
    return tasks

def audit_counts(rows):
    found={}
    for scheme in ('whole','pooled','distinct','paired'):
        a=[v for v in rows if v['scheme']==scheme]
        novel=[v for v in a if v['unseen']]
        counts=lambda obs:dict(Counter(v['result'] for v in obs))
        found[scheme]=dict(selected=len(a)//2,comparisons=len(a),all=counts(a),novel=counts(novel),
                           repetitions=len(set(v['rep'] for v in a)))
    return found

def audit(out,task,pool,verify=False):
    directory=out/task
    jobs=audit_design(out,task)
    policies=list(dict.fromkeys(p for x in jobs.values() if x[2] for p in x[:2]))
    print(task,'unseen partner test',len(policies),'distinct pairs of programs',flush=True)
    values=dict(zip(policies,pool.map(measurement,[(task,p) for p in policies])))
    record(directory/'interventions.json',[dict(policy=p,**values[p]) for p in policies],verify)
    rows=[]
    for (rule,r,t,axis,shift),(p,q,other,novel) in jobs.items():
        result='missing' if not other else {1:'win',-1:'loss',0:'tie'}[compare(values[p],values[q])]
        rows.append(dict(scheme=rule,rep=r,step=t,axis=axis,partner_rep=(r+shift)%REPS,
                         preferred=idof(p),rejected=idof(q),unseen=novel,result=result))
    report_csv(directory/'swaps.csv',rows,verify)
    record(directory/'swaps.json',audit_counts(rows),verify)
    print('PASS',task,'external partner comparisons',audit_counts(rows),flush=True)

def roster(out,task):
    versions={'base':['base'],'start':[START[task]],'manual':[MANUAL[task]]}
    if task=='gpu':
        versions['third']=load(ROOT/'recovery/calibrated/thresholds.json')['cal_cross3']
    runs=load(out/task/'frozen.json')
    for a in ARMS:
        group=[v for v in runs if v['arm']==a]
        assert [v['rep'] for v in group]==list(range(REPS))
        versions[a]=[v['winner'] for v in group]
    for axis,name in enumerate(('only_rank','only_gate')):
        versions[name]=[('base' if x=='base' else
                         tuple(z if i==axis else START[task][i] for i,z in enumerate(x))) for x in versions['paired']]
    return versions
def evaluate_suite(job):
    task,p=job
    return [evaluate(task,p,s,i) for s in SCENARIOS[task]+STRESS[task] for i in TEST]

def estimate(ref,trial):
    a,b=map(lambda x:np.array(x,dtype=float),(ref,trial))
    assert a.shape==b.shape and len(a)>1
    rng=np.random.default_rng(917)
    idx=rng.integers(0,len(a),size=(10000,len(a)))
    draws=100*(1-b[idx].mean(axis=1)/a[idx].mean(axis=1))
    return [float(100*(1-b.mean()/a.mean())),*np.percentile(draws,[2.5,97.5]).tolist()]

def aggregate(versions,measurements,task):
    main=SCENARIOS[task]
    table={}
    for method,group in versions.items():
        pooled=[];weights=[];runs=[];by_scene=defaultdict(list);values=defaultdict(list)
        for rep,p in enumerate(group):
            rows=measurements[idof(p)]
            normal=[x for x in rows if x['scene'] in main]
            metrics=summarize(normal)
            bad=Counter(x['scene'] for x in normal if max(x['limits'])>1+1e-10)
            scenes={s:summarize([x for x in rows if x['scene']==s]) for s in main+STRESS[task]}
            ratios=[mean(v) for v in zip(*(x['limits'] for x in normal))]
            worst=[max(mean(x['limits'][k] for x in normal if x['scene']==s) for s in main)
                   for k in range(len(ratios))]
            runs.append(dict(rep=rep,version=idof(p),**metrics,ok=metrics['risk']<=1,
                             bad=dict(bad),scenes=scenes,worst=worst))
            for x in normal:
                values[x['seed']].append(x['cost'])
                weights.append(x['n']);pooled.append(x['n']*x['cost'])
            for k,x in scenes.items():by_scene[k].append(x['cost'])
        table[method]=dict(n=len(group),cost=mean(x['cost'] for x in runs),
                            weighted=sum(pooled)/sum(weights),ok=sum(int(x['ok']) for x in runs),
                            violations=sum(sum(x['bad'].values()) for x in runs),runs=runs,
                            by_seed=[mean(values[i]) for i in TEST],scenes={s:mean(v) for s,v in by_scene.items()},
                            stress={s:sum(x['scenes'][s]['risk']<=1 for x in runs) for s in STRESS[task]},
                            worst=[max(v) for v in zip(*(x['worst'] for x in runs))])
    for method,x in table.items():
        x['vs']={k:estimate(v['by_seed'],x['by_seed']) for k,v in table.items()}
        x['rep_vs']={}
        for k,v in table.items():
            if x['n']!=REPS or v['n']!=REPS:continue
            wr=Counter({1:'win',-1:'loss',0:'tie'}[compare(a,b)] for a,b in zip(x['runs'],v['runs']))
            x['rep_vs'][k]=dict(cost=estimate([r['cost'] for r in v['runs']],[r['cost'] for r in x['runs']]),
                                 outcome=dict(wr),same=sum(a['sig']==b['sig'] for a,b in zip(x['runs'],v['runs'])))
    return table
def test(out,task,pool,verify=False):
    d=out/task;methods=roster(out,task)
    policies={idof(p):p for ps in methods.values() for p in ps}
    assert len(policies)==len(set(canon(p) for ps in methods.values() for p in ps))
    print(task,'holdout',len(policies),'distinct programs',flush=True)
    measured=dict(zip(policies,pool.map(evaluate_suite,[(task,p) for p in policies.values()])))
    record(d/'policies.json',policies,verify)
    record(d/'test.json',measured,verify)
    result=aggregate(methods,measured,task)
    record(d/'summary.json',result,verify)
    record(d/'statistics.json',training(out,task),verify)
    export=[dict(method=k,rep=h['rep'],version=h['version'],cost=h['cost'],ok=h['ok'],worst=h['risk'],
                 bad=sum(h['bad'].values()),**{s:y['cost'] for s,y in h['scenes'].items()})
            for k,v in result.items() for h in v['runs']]
    report_csv(d/'comparison.csv',export,verify)
    for k,v in result.items():
        print(task,k,round(v['cost'],6),v['ok'],v['n'],v['violations'],'vs base %',round(v['vs']['base'][0],4))
    print('PASS',task,'independent evaluation',flush=True)

def verify_data(out):
    for task in SCENARIOS:
        d=out/task
        stats=training(out,task)
        compare_records(load(d/'statistics.json'),stats,d)
        table=load(d/'test.json')
        assert set(table)==set(load(d/'policies.json'))
        expected={(s,i) for s in SCENARIOS[task]+STRESS[task] for i in TEST}
        base={(x['scene'],x['seed']):x for x in table[idof('base')]}
        for k,rows in table.items():
            assert len(rows)==len(expected) and {(x['scene'],x['seed']) for x in rows}==expected
            assert k==idof(load(d/'policies.json')[k])
            for x in rows:
                b=base[x['scene'],x['seed']]
                assert x['n']==b['n'] and x['n']>0
                tol=(50,.005,.005,.005,.005) if task=='gpu' else (.01,)
                assert [(a-z)/t for a,z,t in zip(x['raw'],b['raw'],tol)]==x['limits']
        compare_records(load(d/'summary.json'),aggregate(roster(out,task),table,task),d)
        audits=audit_design(out,task)
        values={idof(v['policy']):v for v in load(d/'interventions.json')}
        with (d/'swaps.csv').open(encoding='utf-8',newline='') as f:rows=list(csv.DictReader(f))
        assert len(rows)==len(audits)
        for v,((name,r,t,axis,shift),(p,q,other,novel)) in zip(rows,audits.items()):
            assert [v['scheme'],int(v['rep']),int(v['step']),int(v['axis']),int(v['partner_rep'])]==[name,r,t,axis,(r+shift)%REPS]
            assert idof(p)==v['preferred'] and idof(q)==v['rejected'] and str(novel)==v['unseen']
            v['unseen']=novel
            assert v['result']==('missing' if not other else {1:'win',-1:'loss',0:'tie'}[compare(values[idof(p)],values[idof(q)])])
        compare_records(load(d/'swaps.json'),audit_counts(rows),d)
        print('PASS',task,REPS*ROUNDS*len(ARMS),'generator rounds',len(expected)*len(table),
              'unique-policy episodes,',len(rows),'external-partner interventions')
