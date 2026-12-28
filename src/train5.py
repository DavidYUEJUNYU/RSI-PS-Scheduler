"""One execution bank supplies both a recursive generator and a matched shadow learner."""
import random
from itertools import product
from statistics import mean
from .domains import SCENARIOS,baseline
from .attribution import summarize,key,contrasts
from .experiment import load,dump
from .policy5 import Writer5,prompts,check_batch,STEPS
from .credit import save_adapter,checked_adapter
from .learner import fingerprint
from .safe5 import calc
from .transfer import compare_records
from .analysis4 import record
N=4
PANEL=((4500,4501),(4510,4511))
START=('value','gain')
def dev(arg):
    task,p,panels=arg
    sides=[[calc(task,p,sc,s) for sc in SCENARIOS[task] for s in seeds] for seeds in panels]
    rows=sides[0]+sides[1]
    byscene={sc:mean(1-x['cost']/baseline(task,x['scene'],x['seed'])[0] for x in rows if x['scene']==sc)
             for sc in SCENARIOS[task]}
    return dict(A=summarize(sides[0]),B=summarize(sides[1]),all=summarize(rows),
                weak=min(byscene,key=byscene.get),bad=sum(max(x['limits'])>1+1e-10 for x in rows))
def grid(task,rows,parent,pool,cache,panels,n=N):
    codes=[[p]+[x['code'] for x in rows if x['role']==k] for k,p in enumerate(parent)]
    grid={ij:(codes[0][ij[0]],codes[1][ij[1]]) for ij in product(range(n+1),repeat=2)}
    unique=list(dict.fromkeys(p for p in grid.values() if p not in cache))
    cache.update(zip(unique,pool.map(dev,[(task,p,panels) for p in unique])))
    return [dict(i=i,j=j,**cache[p]) for (i,j),p in grid.items()]
def merit(matrix,axis,a,n):
    cells=[matrix[(j,a) if axis else (a,j)] for j in range(n+1)]
    return .7*min(x['all']['cost'] for x in cells)+.3*mean(x['all']['cost'] for x in cells)

def history(rows,chosen,matrix,book,n,step):
    # Same number of extra exposures to each role; comparator revisits its partner
    # from the very same round. No use of future feedback.
    for i,(a,b) in enumerate(chosen['paired']):
        axis=a//n
        book.append((merit(matrix,axis,a%n+1,n),axis,step,i,rows,chosen))
    use=[]; replay=[]
    for axis in range(2):
        past=[x for x in book if x[1]==axis and x[2]<step]
        for x in sorted(past,key=lambda v:v[0]):
            a,b=x[5]['paired'][x[3]]
            key=(axis,x[4][a]['code'])
            if key not in use:
                use.append(key);replay.append(x)
                if sum(i==axis for i,j in use)>=2:break
    batch=list(rows)
    pairs={k:list(v) for k,v in chosen.items()}
    for _,axis,t,i,old,labels in replay:
        for k in pairs:
            a,b=labels[k][i]
            pairs[k].append([len(batch),len(batch)+1])
            batch.extend([old[a],old[b]])
    return batch,pairs,[[t,i] for _,_,t,i,_,_ in replay]

def label(matrix,seed,n=N):
    pairs=contrasts(matrix);rng=random.Random(seed)
    def indices(z):
        d=next(a for a,b,c in z['votes'] if a)
        a,b=z['a']-1+z['axis']*n,z['b']-1+z['axis']*n
        return [a,b] if d==1 else [b,a]
    selected=[];sample=[]
    for axis in [0,1]:
        bank=[x for x in pairs if x['axis']==axis and x['pooled']=='stable']
        valid=sorted([x for x in bank if x['robust']=='stable'],key=lambda x:-x['support'])
        # Never spend two training labels on the same pair of behavioral profiles.
        seen=set();chosen=[]
        for x in valid:
            u,v=indices(x)
            def profile(i):
                side=1+i%n
                return tuple(matrix[(j,side) if axis else (side,j)]['all']['sig'] for j in range(n+1))
            sig=profile(u),profile(v)
            if sig not in seen:
                seen.add(sig);chosen.append([u,v])
        def quality(ij):
            a=ij[0]%n+1
            return merit(matrix,axis,a,n)
        chosen=sorted(chosen,key=quality)[:2]
        selected.extend(chosen)
        sample.extend(indices(x) for x in rng.sample(bank,len(chosen)))
    return dict(paired=selected,random=sample),pairs

def feedback(matrix,rows,parent,ref,n=N):
    def code(axis,j):return rows[axis*n+j-1]['code'] if j else parent[axis]
    i,j=min(matrix,key=lambda k:key(matrix[k]['all']))
    v=matrix[i,j]
    return dict(leader=[code(0,i),code(1,j)],saved=round(100*(1-v['all']['cost']/ref),2),
                weak=v['weak'],bad=v['bad'])
def verify_step(ex,before,after,stats):
    assert len(stats['initial'])==len(stats['end'])==len(ex)
    assert (before!=after)==bool(ex)
    if ex:assert min(stats['norm'])>0 and len(stats['loss'])==STEPS
def run(out,net,pool,task,rep,rounds,panels=PANEL,n=N,quick=False,pre=770000):
    base=out/task
    if net:
        net.reset(pre+rep)
        initial=save_adapter(base,net.snapshot())
        record(out/'model.json',net.info,False)
    cache={}
    a,b=panels
    ref=mean(baseline(task,sc,s)[0] for sc in SCENARIOS[task] for s in a+b)
    parent=list(START);fb=None;book=[]
    for step in range(1,rounds+1):
        path=base/'rounds'/f'{rep:02d}_{step:02d}.json'
        seed=pre+1000*(1+(task=='cache'))+rep*20+step
        qs=prompts(task)
        replay=not net or path.exists()
        if replay:
            z=load(path)
            if step==1 and not net:
                initial=z['before']['paired']
                assert not any(w.any() for k,w in checked_adapter(base,initial).items() if k.endswith('_B'))
        if step==1:states={k:initial for k in ('paired','random')}
        if replay:rows=z['rows']
        else:
            net.restore(checked_adapter(base,states['paired']))
            rows=net.generate(qs,n,seed,True)
        check_batch(rows,seed,n)
        cells=z['cells'] if quick else grid(task,rows,parent,pool,cache,panels,n)
        matrix={(x['i'],x['j']):x for x in cells}
        assert len(matrix)==(n+1)**2
        chosen,contrasts_=label(matrix,seed+90000,n)
        fb=feedback(matrix,rows,parent,ref,n)
        examples,merged,prior=history(rows,chosen,matrix,book,n,step)
        after={};stats={}
        for k in states:
            if replay:
                stats[k]=z['training'][k];after[k]=z['after'][k]
                checked_adapter(base,after[k])
            else:
                net.restore(checked_adapter(base,states[k]))
                stats[k]=net.update(qs,examples,merged[k])
                after[k]=save_adapter(base,net.snapshot())
            verify_step(merged[k],states[k],after[k],stats[k])
        x=dict(task=task,rep=rep,step=step,seed=seed,panels=panels,before=states,parent=parent,
            prompts=qs,rows=rows,cells=cells,comparisons=contrasts_,labels=chosen,rehearsal=prior,feedback=fb,training=stats,after=after)
        record(path,x,replay)
        if not quick:print(task,rep,step,'labels',len(chosen['paired']),fb,'first',rows[0]['code'],rows[n]['code'],flush=True)
        states=after;parent=fb['leader']
    return states
