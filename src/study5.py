"""Matched fresh-code tests, explicit adapter transplants, and independent deployment."""
import gzip,json,random
from collections import Counter
from statistics import mean
from functools import lru_cache
from pathlib import Path
import numpy as np
from .sim import ROOT
from .policy5 import VOCAB,allowed,expression,check_batch,prompts
from .credit import checked_adapter
from .learner import fingerprint
from .train5 import START
from .experiment import dump,load,idof,canon
from .attribution import summarize
from .analysis4 import record,report_csv,estimate,roster
from .transfer import compare_records
from .domains import SCENARIOS,STRESS,baseline
from .ledger import one
from .safe5 import calc
from .verify5 import compare_generation

DOMAINS=('gpu','cache')
CONDITIONS=('frozen','paired','random','transfer','transfer_random','uniform')
TASKS=dict(calibrate=range(4600,4616),direct=range(4700,4716),test=range(4800,4928))
DRAWS=12
HAND=['gain + value - risk','gain + value - risk']
def rounds(out,task,r):
    from train5 import STEPS
    for t in range(1,STEPS+1):yield load(out/task/'rounds'/f'{r:02d}_{t:02d}.json')
def init(out,task,r):
    return next(rounds(out,task,r))['before']['paired']
def origin(out,task,r,c):
    source=DOMAINS[1-DOMAINS.index(task)] if c.startswith('transfer') else task
    if c=='uniform':return None,None
    if c=='frozen':return source,init(out,task,r)
    kind='random' if 'random' in c else 'paired'
    h=load(out/source/'endpoints.json')[r][kind]
    assert h==list(rounds(out,source,r))[-1]['after'][kind]
    return source,h
def uniform(seed):
    rng=random.Random(seed)
    rows=[]
    for role in [0,1]:
        for _ in range(DRAWS):
            ids=[];p=[]
            for j in range(5):
                a=allowed(ids);p.append([1/len(a)]*len(a))
                ids.append(a[int(rng.random()*len(a))])
            rows.append(dict(role=role,p=p,ids=ids,code=expression(ids)))
    return rows
def catalog(out,net,task,verify=False):
    from train5 import REPS
    groups={c:[] for c in CONDITIONS}
    logs=out/task/'new'
    for r in range(REPS):
        seen={}
        for src in DOMAINS:
            seen[src]=set()
            for z in rounds(out,src,r):
                for x in z['cells']:
                    a,b=x['i'],x['j']
                    k=len(z['rows'])//2
                    seen[src].add((z['rows'][a-1]['code'] if a else z['parent'][0],
                                z['rows'][k+b-1]['code'] if b else z['parent'][1]))
        seed=(920000 if task=='gpu' else 930000)+r
        qs=prompts(task)
        for arm in CONDITIONS:
            src,h=origin(out,task,r,arm)
            path=logs/f'{arm}_{r:02d}.json'
            if h:w=checked_adapter(out/src,h)
            if arm=='uniform':
                rows=uniform(seed)
            elif verify or path.exists():
                rows=load(path)['rows']
                if net and verify:
                    net.restore(w)
                    compare_generation(net.generate(qs,DRAWS,seed),rows)
                    if arm=='frozen':
                        net.enable=False
                        compare_generation(net.generate(qs,DRAWS,seed),rows)
                        net.enable=True
            else:
                net.restore(w)
                assert fingerprint(net.snapshot())==h
                rows=net.generate(qs,DRAWS,seed)
                if arm=='frozen':
                    net.enable=False
                    compare_generation(net.generate(qs,DRAWS,seed),rows)
                    net.enable=True
            check_batch(rows,seed,DRAWS)
            combos=[[x['code'],y['code']] for x,y in zip(rows[:DRAWS],rows[DRAWS:])]
            record(path,dict(source=src,target=task,rep=r,model=h,prompts=qs,seed=seed,
                   rows=rows,policies=combos,seen=[tuple(p) in seen.get(src,set()) for p in combos]),verify)
            groups[arm].append(combos)
        if net:print('GEN',task,r,DRAWS*len(CONDITIONS),flush=True)
    return groups

def legacy(task):
    prev=ROOT/'study4'
    a=roster(prev,task)
    def wrap(p):return 'base' if p=='base' else dict(old=p)
    controls={'v4':[wrap(dict(overlay=p)) if p!='base' else 'base' for p in a['paired']],
              'v4pick':[wrap(load(prev/task/'budget'/'selection.json')['paired']['winner']['policy'])]}
    if task=='gpu':controls['v3']=[wrap(p) for p in a['third']]
    return controls

def episode(task,p,sc,s):
    if isinstance(p,dict):
        if 'old' in p:return one(task,p['old'],sc,s)
        return calc(task,p['code'],sc,s,**p['opts'])
    return calc(task,p,sc,s)
def collect(job):
    task,p,mode=job
    scenes=SCENARIOS[task]+(STRESS[task] if mode=='test' else ())
    return [episode(task,p,sc,s) for sc in scenes for s in TASKS[mode]]
def write_data(path,data):
    # Each record is sufficient to check every comparison against the common reference.
    path.parent.mkdir(parents=True,exist_ok=True)
    b=json.dumps(data,separators=(',',':'),allow_nan=False).encode()
    temp=path.with_suffix('.tmp')
    temp.write_bytes(gzip.compress(b,compresslevel=5,mtime=0))
    temp.replace(path)
def archived(row):
    # JSON represents tuples as arrays. Preserve every value, including full-precision floats.
    return json.loads(json.dumps(row,allow_nan=False))
def read_data(path):return json.loads(gzip.decompress(path.read_bytes()))

def data(out,mode,task,policies,pool,verify):
    folder=out/task/mode
    index={idof(p):p for p in policies}
    assert len(index)==len(set(canon(p) for p in policies))
    record(folder/'programs.json',index,verify)
    print(task,mode,'policies',len(index),flush=True)
    keys=sorted(index)
    res={}
    for start in range(0,len(keys),64):
        ks=keys[start:start+64]
        path=folder/f'rows_{start:04d}.json.gz'
        if path.exists():
            old=read_data(path)
            if sorted(old)!=ks:raise ValueError('archive index mismatch')
        if pool and (not path.exists() or verify):
            now=dict(zip(ks,pool.map(collect,[(task,index[k],mode) for k in ks])))
            if verify or path.exists():
                if old!=archived(now):raise ValueError(str(path)+' differs in replay')
            else:write_data(path,now)
        else:now=old
        res.update(now)
        print('episodes',task,mode,len(res),len(index),flush=True)
    scenes=SCENARIOS[task]+(STRESS[task] if mode=='test' else ())
    order=[(sc,s) for sc in scenes for s in TASKS[mode]]
    tol=(50.,.005,.005,.005,.005) if task=='gpu' else (.01,)
    for h,rows in res.items():
        assert [(v['scene'],v['seed']) for v in rows]==order
        for v,b in zip(rows,res[idof('base')]):
            assert v['n']==b['n'] and v['n']>0 and len(v['raw'])==len(tol)
            assert v['limits']==[(l-r)/t for l,r,t in zip(v['raw'],b['raw'],tol)]
    print('PASS',task,mode,len(res)*len(order),'unique episodes',flush=True)
    return res
def bad(x):return max(x['limits'])>1+1e-10
def catalog_flat(groups):
    return ['base']+[p for runs in groups.values() for ps in runs for p in ps]
def choose(groups,res):
    counts={}
    for h,rows in res.items():
        v=summarize(rows)
        count=sum(bad(x) for x in rows)
        counts[h]=dict(**v,bad=count,ok=v['risk']<=1 and count*20<=len(rows))
    chosen={}
    for k in (4,DRAWS):
        for arm,trials in groups.items():
            name=arm if k==DRAWS else arm+'_4'
            chosen[name]=[]
            for ps in trials:
                eligible=[p for p in ['base']+ps[:k] if counts[idof(p)]['ok']]
                chosen[name].append(min(eligible,key=lambda p:counts[idof(p)]['cost']))
    return dict(summary=counts,selected=chosen)

def deployment(out,task,chosen):
    from train5 import REPS
    g={k:[[p] for p in run] for k,run in chosen.items()}
    extras=dict(base=['base'],start=[list(START)],hand=[HAND],**legacy(task))
    extras['last']=[list(rounds(out,task,r))[-1]['feedback']['leader'] for r in range(REPS)]
    variants=({'short':dict(window=4,rate=3.5,warmup=4000,relief=False),
               'no_drain':dict(relief=False)} if task=='gpu' else {'debt_only':dict(backup=True)})
    for k,opts in variants.items():
        extras[k]=[dict(code=p,opts=opts) if p!='base' else 'base' for p in chosen['paired']]
    for k,ls in extras.items():g[k]=[[p] for p in ls]
    return g

def summarize_set(task,mode,g,res):
    seeds=TASKS[mode]
    main=SCENARIOS[task]
    cases=main+(STRESS[task] if mode=='test' else ())
    def extract(rows):
        normal=rows[:len(seeds)*len(main)]
        costs=np.array([x['cost'] for x in rows]).reshape(len(cases),-1)
        by=costs[:len(main)].mean(0)
        weight=sum(x['n'] for x in normal)
        m=summarize(normal)
        scenes={}
        for j,sc in enumerate(cases):
            part=rows[j*len(seeds):(j+1)*len(seeds)]
            scenes[sc]=dict(cost=float(costs[j].mean()),risk=summarize(part)['risk'],
                    bad=sum(bad(x) for x in part),raw=np.mean([x['raw'] for x in part],axis=0).tolist())
        return dict(**m,ok=m['risk']<=1,bad=sum(bad(x) for x in normal),by_seed=by.tolist(),
                    weighted=sum(x['n']*x['cost'] for x in normal)/weight,scenes=scenes)
    metrics={h:extract(r) for h,r in res.items()}
    buckets={'base':[['base']],**g}
    def avg(x,k):return mean(v[k] for v in x)
    table={}
    for name,batches in buckets.items():
        runs=[[metrics[idof(p)] for p in batch] for batch in batches]
        a=sum(runs,[]);n=len(a)
        table[name]=dict(n=n,ok=sum(x['ok'] for x in a),bad=sum(x['bad'] for x in a),total=n*len(seeds)*len(main),
            cost=avg(a,'cost'),weighted=avg(a,'weighted'),by_rep=[avg(run,'cost') for run in runs],
            by_seed=np.mean([v['by_seed'] for v in a],axis=0).tolist(),
            scenes={sc:dict(cost=mean(x['scenes'][sc]['cost'] for x in a),
                        bad=sum(x['scenes'][sc]['bad'] for x in a),ok=sum(x['scenes'][sc]['risk']<=1 for x in a),
                        raw=np.mean([x['scenes'][sc]['raw'] for x in a],axis=0).tolist()) for sc in cases})
    for name,x in table.items():
        x.update(saved=100*(1-x['cost']/table['base']['cost']),weighted_saved=100*(1-x['weighted']/table['base']['weighted']))
        cmp={}
        for k in ('base','frozen','random','hand','v4','paired','transfer_random','uniform','frozen_4'):
            if k not in table or k==name:continue
            ref=table[k]
            v=dict(seed=estimate(ref['by_seed'],x['by_seed']))
            if len(x['by_rep'])==len(ref['by_rep'])>1:
                delta=np.subtract(ref['by_rep'],x['by_rep'])
                v.update(rep=estimate(ref['by_rep'],x['by_rep']),p=flip(delta),win=int(np.sum(delta>1e-10)),
                         loss=int(np.sum(delta< -1e-10)))
            cmp[k]=v
        x['compare']=cmp
    return table

def flip(diff):
    # Exact two-sided conditional sign-flip under pairwise exchangeability.
    s=np.array([0.])
    for v in diff:s=np.concatenate((s+v,s-v))
    return float(np.mean(abs(s)>=abs(sum(diff))-1e-10))
def holm(values):
    out={};prev=0.
    for i,k in enumerate(sorted(values,key=values.get)):
        prev=min(1.,max(prev,(len(values)-i)*values[k]))
        out[k]=prev
    return out
def results(out,group,task,mode,pool,verify):
    folder=out/task/mode
    if mode=='test':
        frozen=load(out/task/'calibrate'/'decision.json')['selected']
        group=deployment(out,task,frozen)
        record(folder/'roster.json',group,verify)
    res=data(out,mode,task,catalog_flat(group),pool,verify)
    if mode=='calibrate':
        record(folder/'decision.json',choose(group,res),verify)
        return
    table=summarize_set(task,mode,group,res)
    record(folder/'summary.json',table,verify)
    lines=[]
    for k,x in table.items():
        print(task,mode,k,round(x['saved'],4),x['ok'],x['n'],x['bad'],x['total'],flush=True)
        lines.append(dict(method=k,**{h:x[h] for h in ('n','ok','bad','total','cost','saved','weighted_saved')}))
    report_csv(folder/'table.csv',lines,verify)
    return table

def corrected(out,verify):
    tests={}
    for task in DOMAINS:
        r=load(out/task/'direct'/'summary.json')
        for k in ('paired','transfer'):tests[task+'_'+k]=r[k]['compare']['frozen']['p']
    record(out/'adjusted.json',dict(raw=tests,adjusted=holm(tests)),verify)
    print('multiple comparison',holm(tests))
