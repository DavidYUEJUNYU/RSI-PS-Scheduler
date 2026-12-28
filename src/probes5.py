"""A pair and its two partner checks stay together. Exact sampling without replacement."""
from collections import Counter,defaultdict
from statistics import mean
from math import comb
import csv
from .sim import ROOT
from .transfer import paths
from .attribution import preferences,contrasts,compare
from .learner import OnlineWriter,TYPES
from .credit import checked_adapter,make_examples
from .experiment import dump,load,idof
from .analysis4 import report_csv,record
from .transfer import score
PRE=ROOT/'study4'

def groups(task):
    for r in range(10):
        for t in range(1,6):
            z=load(paths(PRE,task,'fixed',r,t))
            mat={(v['i'],v['j']):v for v in z['matrix']}
            pairs=contrasts(mat)
            for rule in ('pooled','paired'):
                for k,a,b in preferences(mat,pairs,rule):
                    yield z,rule,k,a,b

def query(task):
    for z,rule,k,a,b in groups(task):
        if rule=='paired':
            ex=make_examples([dict(kind=TYPES[k],positive=a,negative=b)],z['queries'],z['batch'])
            yield [z['rep'],z['step'],k,a,b],ex

def probe(d,path,verify=False):
    """Save margins for every pair for all repetitions, including no-op adapters."""
    net=OnlineWriter(path) if path else None
    for task,src in [('gpu','cache'),('cache','gpu')]:
        data=list(query(task))
        fp=d/(task+'_probe.json')
        ids=[z[0] for z in data]
        rows=[]
        adapters=[load(paths(PRE,src,'paired',r,5))['after'] for r in range(10)]
        adapters.insert(0,load(paths(PRE,src,'paired',0,1))['before'])
        if not net or verify:old=load(fp)
        for n,h in enumerate(adapters):
            weights=checked_adapter(PRE/src,h)
            if net:
                net.restore(weights)
                probs=[]
                with net.t.no_grad():
                    for i in range(0,len(ids),4):
                        p=net.likelihood([x for _,e in data[i:i+4] for x in e])
                        probs+=p.cpu().tolist()
                if verify:
                    import numpy as np
                    np.testing.assert_allclose(probs,old['rows'][n]['logp'],rtol=.0001,atol=.0001)
            if not net or verify:probs=old['rows'][n]['logp']
            assert len(probs)==len(ids)
            rows.append(dict(adapter=h,logp=probs,win=mean(float(a>b) for a,b in probs),margin=mean(a-b for a,b in probs)))
        record(fp,dict(source=src,target=task,pairs=ids,rows=rows),not net or verify)
        print('old probe',src,task,len(ids),[(k,rows[0][k],mean(v[k] for v in rows[1:])) for k in ('margin','win')],flush=True)

def grid(job):
    task,p=job
    return score(task,p,tuple(range(4100,4108)))

def evaluate_swaps(task,d,pool,verify):
    trials=[]
    for z,rule,k,a,b in groups(task):
        for delta in (3,4):
            r=(z['rep']+delta)%10
            other=load(paths(PRE,task,'fixed',r,z['step']))['parsed'][1-k][1]
            assert other and other not in z['parsed'][1-k]
            def combine(i):
                s=z['parsed'][k][i]
                return (other,s) if k else (s,other)
            trials.append((rule,z['rep'],z['step'],k,r,combine(a),combine(b)))
    codes=list(dict.fromkeys(p for x in trials for p in x[-2:]))
    path=d/(task+'_external.json')
    if pool is not None:
        scores=dict(zip(codes,pool.map(grid,[(task,c) for c in codes])))
    else:scores={tuple(x['policy']):x['metric'] for x in load(path)}
    record(path,[dict(policy=p,metric=scores[p]) for p in codes],verify)
    rows=[]
    for rule,r,t,axis,b,a,c in trials:
        v=compare(scores[a],scores[c])
        rows.append(dict(scheme=rule,rep=r,step=t,axis=axis,partner_rep=b,preferred=idof(a),
             rejected=idof(c),unseen=True,result={0:'tie',1:'win',-1:'loss'}[v]))
    report_csv(d/(task+'_external.csv'),rows,verify)
    return rows

def exact(xs,k):
    """Integer coefficients of product (1 + z * y**x_i) at degree k in z."""
    if not 0<=k<=len(xs):raise ValueError('unavailable stratum')
    dp=[Counter() for _ in range(k+1)]
    dp[0][0]=1
    for i,x in enumerate(xs):
        for j in range(min(i+1,k),0,-1):
            for s,n in dp[j-1].items():dp[j][s+x]+=n
    assert sum(dp[k].values())==comb(len(xs),k)
    return dp[k]

def match(rows,role):
    units=defaultdict(lambda:defaultdict(list))
    for v in rows:
        if v['scheme'] not in ('pooled','paired'):continue
        units[v['scheme']][tuple(int(v[k]) for k in ('axis','rep','step'))].append(v['result'])
    assert all(len(x)==2 for r in units.values() for x in r.values())
    nt=len(units['paired'])
    out=dict(n=nt,pool=len(units['pooled']))
    for metric in ['loss','tie','win','net']:
        def count(a):return a.count(metric) if metric!='net' else a.count('win')-a.count('loss')
        obs=sum(count(a) for a in units['paired'].values())
        pmf=Counter({0:1})
        sizes=[]
        for group in [(0,),(1,)] if role else [(0,1)]:
            xs=[count(a) for k,a in units['pooled'].items() if k[0] in group]
            k=sum(int(x[0] in group) for x in units['paired'])
            sizes.append([len(xs),k])
            sub=exact(xs,k);tmp=Counter()
            for i,n in pmf.items():
                for j,m in sub.items():tmp[i+j]+=m*n
            pmf=tmp
        N=sum(pmf.values())
        def q(p):
            acc=0
            for x in sorted(pmf):
                acc+=pmf[x]
                if acc>=N*p:return x
        out['sizes']=sizes
        out[metric]=dict(observed=obs,random=sum(i*v for i,v in pmf.items())/N,
             interval=[q(.025),q(.975)],at_least_as_good=sum(v for i,v in pmf.items()
                if (i<=obs if metric in ('loss','tie') else i>=obs))/N,ways={str(i):v for i,v in sorted(pmf.items())})
    return out

def run(out,pool,verify):
    scores={}
    for task in ('gpu','cache'):
        with (PRE/task/'swaps.csv').open(encoding='utf8',newline='') as f:original=list(csv.DictReader(f))
        fresh=evaluate_swaps(task,out,pool,verify)
        for name,rows in [('archive',original),('fresh',fresh)]:
            for role in [False,True]:
                k=f"{task}_{name}_{int(role)}";v=scores[k]=match(rows,role)
                print(k,v['sizes'],[(m,v[m]['observed'],round(v[m]['random'],4),round(v[m]['at_least_as_good'],6)) for m in ('loss','win','net')])
    record(out/'matching.json',scores,verify)
