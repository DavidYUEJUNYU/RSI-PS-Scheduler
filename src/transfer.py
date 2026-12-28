"""One training loop and a separate archive selection stage for two online tasks."""
from itertools import product
from pathlib import Path
from functools import lru_cache
import json
from .attribution import summarize,key,select,contrasts,preferences
from .experiment import canon,dump,load
from .domains import NAMES_BY_TASK, TASK,ROLES, SCENARIOS, START, evaluate, parse
from .credit import checked_adapter,save_adapter,verify_update,make_examples,check_codes
from .programs import clean
from .learner import TYPES,fingerprint,SYS
from .grammar import GrammarWriter
REPS=10
ROUNDS=5
ARMS=('paired','fixed','whole','pooled')
PANELS={'A':(2200,2201),'B':(2210,2211)}
VALID=tuple(range(2300,2316))
INSPECT=tuple(range(2400,2408))
TEST=tuple(range(2600,2660))

def queries(task,parent,metrics,last):
    unit=('constraint component 0 = wait, 1..4 = stall rates' if task=='gpu'
          else 'constraint component 0 = miss rate')
    context=TASK[task]+' A normalized constraint above 1 violates the limit; '+unit+'.'
    return (context+'\nCurrent basis and alarm: '+canon(parent)+'\nCurrent measured cost, maximum normalized constraint and scene: '+
            canon({k:metrics[k] for k in ('cost','risk','scene','metric')})+
            '\nLast trial: '+canon(last)+'\nDiagnose the main issue and suggest a change in ONE short sentence.')
def coding(task,q,idea):
    return {k:q.rsplit('\n',1)[0]+'\nDiagnosis: '+idea.strip()+'\nComplete just the new '+v+
            '. Combine at least two of the listed variables into one short Python formula using arithmetic, min, max or abs. End with newline.'
            for k,v in ROLES[task].items()}

@lru_cache(maxsize=16000)
def score(task,p,seeds):
    return summarize([evaluate(task,p,sc,i) for sc in SCENARIOS[task] for i in seeds])

def dev(arg):
    task,p=arg
    rows={k:[evaluate(task,p,sc,s) for sc in SCENARIOS[task] for s in ids] for k,ids in PANELS.items()}
    return dict(A=summarize(rows['A']),B=summarize(rows['B']),all=summarize(rows['A']+rows['B']))

class Grid:
    def __init__(self,task,pool):
        self.task=task
        self.pool=pool
        self.cache={}
    def values(self,policies):
        todo=list(dict.fromkeys(p for p in policies if p not in self.cache))
        self.cache.update(zip(todo,self.pool.map(dev,[(self.task,p) for p in todo])))
        return [self.cache[p] for p in policies]
    def matrix(self,parent,batch):
        options=[]
        for role,initial in zip(TYPES,parent):
            os=[initial]
            for x in batch[role]:
                try:
                    v=clean(x['raw'])
                    parse(self.task,role,v)
                except ValueError:v=None
                os.append(v)
            options.append(os)
        policies={(i,j):(a,b) for (i,a),(j,b) in product(*map(enumerate,options)) if a and b}
        matrix=dict(zip(policies,self.values(policies.values())))
        return matrix,policies,options

def compare_records(old,new,title):
    if canon(old)!=canon(new):
        diff=[k for k in set(old)|set(new) if canon(old.get(k))!=canon(new.get(k))] if type(old)==dict else []
        raise AssertionError(f'archive mismatch at {title} {diff}')

def paths(out,task,arm,r,t):
    return out/task/'rounds'/f'{arm}_{r:02d}_{t}.json'

def trajectory(grid,out,arm,r,writer=None):
    task=grid.task
    adapter_dir=out/task
    if writer:
        writer.reset(160000+r)
        h=save_adapter(adapter_dir,writer.snapshot())
    else:
        h=load(paths(out,task,arm,r,1))['before']
        import numpy as np
        if any(np.any(x) for name,x in checked_adapter(adapter_dir,h).items() if name.endswith('_B')):
            raise ValueError('nonzero initial B')
    parent=START[task]
    history=None
    route=[parent]
    for t in range(1,ROUNDS+1):
        seed=(731000 if task=='gpu' else 831000)+r*100+2*t
        name=paths(out,task,arm,r,t)
        q=queries(task,parent,grid.values([parent])[0]['all'],history)
        repeat=not writer or name.exists()
        if repeat:
            old=load(name)
            if old['before']!=h or old['query']!=q:raise ValueError('parent or diagnostic input mismatch')
            idea,batch=old['diagnosis'],old['batch']
        else:
            if fingerprint(writer.snapshot())!=h:raise ValueError('broken generator link')
            idea=writer.batch([(q,'Diagnosis:')],42,seed)[0]
        qs=coding(task,q,idea['raw'])
        if not repeat:batch=writer.code(qs,seed+1)
        check_codes(batch)
        matrix,policies,options=grid.matrix(parent,batch)
        comparisons=contrasts(matrix)
        wp,summary=select(matrix)
        leader=policies[wp]
        summary.update(reversals=sum(z['pooled']=='reversal' for z in comparisons),
                       distinct_paths=len(set(v['all']['sig'] for v in matrix.values())))
        prefs=[dict(kind=TYPES[k],positive=a,negative=b) for k,a,b in preferences(matrix,comparisons,arm)]
        if repeat:
            stat=old['training'];new=old['after']
            w=checked_adapter(adapter_dir,new)
            if writer:writer.restore(w)
        else:
            stat=writer.learn(make_examples(prefs,qs,batch))
            new=save_adapter(adapter_dir,writer.snapshot())
        verify_update(prefs,h,new,stat)
        rec=dict(task=task,arm=arm,rep=r,step=t,seed=seed,parent=parent,before=h,after=new,
                 system=SYS,query=q,diagnosis=idea,queries=qs,batch=batch,parsed=options,
                 matrix=[dict(i=i,j=j,**v) for (i,j),v in matrix.items()],contrasts=comparisons,
                 preference=prefs,training=stat,winner=wp,leader=leader,feedback=summary)
        if repeat:compare_records(old,rec,str(name))
        else:dump(name,rec)
        print(task,arm,r,t,'dev',round(summary['cost'],4),'risk',round(summary['constraint'],4),
              'prefs',len(prefs),'winner',wp,'adapter',new[:9],flush=True)
        parent,h,history=leader,new,summary
        if leader not in route:route.append(leader)
    return dict(task=task,arm=arm,rep=r,seq=route,adapter=h)

def train(out,task,pool,path=None,limit=REPS):
    grid=Grid(task,pool)
    writer=GrammarWriter(path,NAMES_BY_TASK[task]) if path else None
    model=out/task/'model.json'
    if writer:
        if model.exists():compare_records(load(model),writer.info,model)
        else:dump(model,writer.info)
    runs=[]
    for r in range(limit):
        for arm in ARMS:runs.append(trajectory(grid,out,arm,r,writer))
    return runs

def validation_job(arg):
    task,p=arg
    return score(task,p,VALID)
def freeze(out,task,pool,runs,save=False):
    options=list(dict.fromkeys(['base']+[p for run in runs for p in run['seq']]))
    table=dict(zip(options,pool.map(validation_job,[(task,p) for p in options])))
    for d in runs:
        candidates=['base']+list(d['seq'])
        # Keep a safety margin on the validation panel; test uses the original limits.
        win=min(candidates,key=lambda p:key(table[p],.90))
        d.update(validation=[table[p] for p in candidates],winner=win)
    dest=out/task/'frozen.json'
    if save and not dest.exists():dump(dest,runs)
    else:compare_records(load(dest),runs,dest)
    print('PASS',task,len(runs),'validation selections,',len(options),'distinct candidates',flush=True)
    return runs
