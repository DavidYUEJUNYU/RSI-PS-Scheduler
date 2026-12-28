"""Separate follow-up. Prefix-only deviation control and empirical tail check."""
from collections import OrderedDict,deque
from statistics import mean
from .domains import (evaluate,cache,gpu_router,SCENARIOS,STRESS,baseline,signature)
from .sim import BASE,prefill,decode,simulate
from .experiment import idof,load,canon
from .attribution import summarize
from .analysis4 import roster,record,report_csv,estimate

CAL=tuple(range(2800,2832))
HOLD=tuple(range(3000,3100))
NAMES=('base','manual','third','paired','fixed','whole','pooled')
class Budget:
    """One coordinate per observable restriction. Avoid spending credit on a rejected action."""
    def __init__(self,k):
        self.credit=[0.]*k
        self.spent=[0.]*k
    def available(self,change):
        return all(s+v<=c+1e-12 for s,c,v in zip(self.spent,self.credit,change))

class MissDebt:
    def __init__(self):
        self.shadow=OrderedDict()
        self.book=Budget(1)
    def __call__(self,key,hit,i):
        reference=key in self.shadow
        if reference:self.shadow.move_to_end(key)
        else:
            if len(self.shadow)==12:self.shadow.popitem(last=False)
            self.shadow[key]=True
        self.book.credit[0]=.01*(i+1)
        self.book.spent[0]+=int(reference)-int(hit)
        return not self.book.available([0.])

def protect_gpu(p):
    raw=gpu_router(p)
    past=deque()
    book=Budget(4)
    def act(cards,t,L,g,i,thr):
        book.credit[g]+=127*.005
        past.append(t)
        while past[0]<=t-4000:past.popleft()
        j=raw(cards,t,L,g,i,thr)
        baseline=min(range(4),key=lambda a:cards[a].load)
        if baseline==j or t<4000 or len(past)>14:return baseline
        def exposure(c):
            gap=prefill(L)+decode(c.load+1,c.kv+L+1)
            return [n if gap>th else 0 for n,th in zip(c.counts,thr)]
        bill=[max(x-y,0) for x,y in zip(exposure(cards[j]),exposure(cards[baseline]))]
        if not book.available(bill):return baseline
        for k,n in enumerate(bill):book.spent[k]+=n
        return j
    return act

def one(task,pol,sc,s):
    if pol=='base' or not isinstance(pol,dict) or 'overlay' not in pol:return evaluate(task,pol,sc,s)
    candidate=pol['overlay']
    if task=='gpu':
        a=[]
        y=simulate(BASE,sc,s,router=protect_gpu(candidate),audit=a)
        assert len(a)==y['completed']==y['n']
        cur=y['e'],(y['tt'],*y['risk']),y['n'],signature(v[4] for v in a)
        tol=(50.,.005,.005,.005,.005)
    else:
        cur=cache(candidate,sc,s,MissDebt())
        tol=(.01,)
    ref=baseline(task,sc,s)
    assert cur[2]==ref[2]
    return dict(scene=sc,seed=s,n=cur[2],cost=cur[0],raw=cur[1],
                limits=[(a-b)/t for a,b,t in zip(cur[1],ref[1],tol)],behavior=cur[3])

def work(arg):
    task,p,confirm=arg
    scenes=SCENARIOS[task]+(STRESS[task] if confirm else ())
    seeds=HOLD if confirm else CAL
    return [one(task,p,s,i) for s in scenes for i in seeds]
def controls(out,task):
    models=roster(out,task)
    groups={k:models[k] for k in NAMES if k in models}
    for name,ps in list(groups.items()):
        if name not in ('base','third'):
            groups[name+'_safe']=[dict(overlay=p) if p!='base' else p for p in ps]
    return groups
def candidates(groups):
    out={idof(p):p for ps in groups.values() for p in ps}
    assert len(out)==len(set(canon(p) for ps in groups.values() for p in ps))
    return out
def pick(groups,results):
    selected={}
    for k in ('paired','fixed','whole','pooled','manual'):
        choices={'base':groups['base'],k:groups[k],k+'_safe':groups[k+'_safe']}
        trials=[]
        for name,ps in choices.items():
            for r,p in enumerate(ps):
                data=results[idof(p)]
                metric=summarize(data)
                bad=sum(max(x['limits'])>1+1e-10 for x in data)
                trials.append(dict(group=name,rep=r,policy=p,**metric,bad=bad,
                                   eligible=metric['risk']<=1 and bad*20<=len(data)))
        win=min((z for z in trials if z['eligible']),key=lambda z:z['cost'])
        selected[k]=dict(winner=win,candidates=trials)
    return selected
def describe(groups,results,task):
    # Use the same paired resampling procedure as the first cohort.
    table={}
    for name,ps in groups.items():
        trajectory=[];info=[];bad=0
        total=units=0
        for r,p in enumerate(ps):
            rows=results[idof(p)]
            normal=[v for v in rows if v['scene'] in SCENARIOS[task]]
            summary=summarize(normal)
            failures=sum(max(x['limits'])>1+1e-10 for x in normal)
            by={sc:summarize([x for x in rows if x['scene']==sc]) for sc in SCENARIOS[task]+STRESS[task]}
            worst=[max(mean(x['limits'][k] for x in normal if x['scene']==sc) for sc in SCENARIOS[task])
                   for k in range(len(normal[0]['limits']))]
            info.append(dict(rep=r,version=idof(p),**summary,bad=failures,details=by,worst=worst))
            bad+=failures
            for x in normal:
                total+=x['cost']*x['n'];units+=x['n']
            trajectory.append([mean(v['cost'] for v in normal if v['seed']==s) for s in HOLD])
        table[name]=dict(n=len(ps),ok=sum(z['risk']<=1 for z in info),bad=bad,
             fraction=bad/(len(ps)*len(HOLD)*len(SCENARIOS[task])),
             cost=mean(z['cost'] for z in info),weighted=total/units,versions=info,
             worst=[max(x) for x in zip(*(z['worst'] for z in info))],
             by_seed=list(map(mean,zip(*trajectory))),
             shift=[sum(z['details'][sc]['risk']<=1 for z in info) for sc in STRESS[task]])
    for name,x in table.items():
        x['vs']={k:estimate(v['by_seed'],x['by_seed']) for k,v in table.items()}
    return table

def main(out,task,mode,pool):
    d=out/task/'budget'
    groups=controls(out,task)
    lookup=candidates(groups)
    for confirm in (False,True):
        if confirm and mode=='calibrate' or not confirm and mode=='confirm':continue
        tag='holdout' if confirm else 'calibration'
        print(task,tag,len(lookup),'distinct programs',flush=True)
        if mode=='quick':
            rows=load(d/(tag+'.json'))
            keys={(scene,s) for scene in SCENARIOS[task]+(STRESS[task] if confirm else ())
                  for s in (HOLD if confirm else CAL)}
            refs={(x['scene'],x['seed']):x for x in rows[idof('base')]}
            assert set(rows)==set(lookup)
            for run in rows.values():
                assert len(run)==len(keys) and {(x['scene'],x['seed']) for x in run}==keys
                for x in run:
                    b=refs[x['scene'],x['seed']]
                    assert x['n']==b['n'] and x['n']>0
                    limits=(50,.005,.005,.005,.005) if task=='gpu' else (.01,)
                    assert [(a-z)/v for a,z,v in zip(x['raw'],b['raw'],limits)]==x['limits']
        else:
            rows=dict(zip(lookup,pool.map(work,[(task,p,confirm) for p in lookup.values()])))
            record(d/(tag+'.json'),rows,mode=='replay')
        if not confirm:
            record(d/'selection.json',pick(groups,rows),mode in ('quick','replay'))
        else:
            choice=load(d/'selection.json')
            for k,x in choice.items():groups[k+'_selected']=[x['winner']['policy']]
            summary=describe(groups,rows,task)
            record(d/'summary.json',summary,mode in ('quick','replay'))
            fields=('cost','weighted','n','ok','bad','fraction')
            report_csv(d/'rows.csv',[dict(method=k,**{i:v[i] for i in fields}) for k,v in summary.items()],mode in ('quick','replay'))
            for k,v in summary.items():
                print(k,round(v['cost'],4),'valid',v['ok'],v['n'],'bad',v['bad'],'saved',round(v['vs']['base'][0],3))
        print('PASS',task,tag,sum(map(len,rows.values())),'rows',flush=True)
