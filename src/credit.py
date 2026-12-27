"""Factorial code interventions, credit assignment and reproducible model updates."""
from itertools import combinations,product
from pathlib import Path
import json,math
import numpy as np
from .learner import OnlineWriter,SYS,PREFIX,TYPES,K,arrays,fingerprint
from .programs import Judge,Estimator,compile_line,clean,SPLITS,readrows
from .experiment import dump,load,canon,idof,save_csv
from .revision import INIT,assert_same
from .sim import ROOT,BASE,SCENES
from .forks import collect

ARMS=('cross','whole','fixed')
REPS=3
STEPS=5
SPLITS.update(build=range(710,712),select=range(730,736),hold=range(800,820))
REFERENCE=ROOT/'evolution'
GUIDE="""Optimize a 4-GPU router for energy per 1000 tokens. Every traffic class must complete, mean extra P95 first-token wait <=50 ms and late-gap increase <=0.5 percentage points per group. Your nonlinear feature will be added to a ridge model of energy, delay and stalls. A separate congestion alarm >=0.5 overrides learned scoring and uses least-load. High alarms sacrifice savings. Improve this system using its error and measured failures."""
BF="""Write one new nonlinear product or interaction of at least two observations for regression. Variables: idle (1 if reference idle), fill (alternate occupancy), floor (minimum occupancy), life (remaining work fraction), size (prompt length fraction), late (exposed count divided by 4), wait (extra wait divided by 50), pressure (cluster occupancy)."""
GF="""Write a numeric congestion alarm relative to threshold 0.5. Protect against bursts while avoiding alarms under light traffic. Variables: pressure (cluster occupancy), peak (max occupancy), floor (min occupancy), queue (backlog divided by 16), fast (arrival rate over 1 second divided by 20), slow (rate over 5 seconds divided by 20), spread (occupancy range)."""
FORMAT="""Complete one short Python expression on a single line. Only use the named variables in this last task, decimal constants, abs, min, max, arithmetic + - * / and parentheses. No extra names or imports. End with newline."""
PROBE='Design a transferable low-cost rule to prevent burst delays while allowing light-load packing. No previous code or scores available.'

def verify_fit():
    # Rebuild all training labels used in this study, with no model or GPU.
    for split in ('fit','probe'):
        old=readrows(REFERENCE/'forks'/(split+'.csv'))
        new=collect(split)
        if len(new)!=len(old):raise ValueError('label count')
        for a,b in zip(old,new):
            if set(a)!=set(b) or any(a[k]!=v if k=='scene' else not math.isclose(float(a[k]),v,rel_tol=1e-10,abs_tol=1e-8) for k,v in b.items()):
                raise ValueError('paired label mismatch')

def brief(v):
    return {k:round(float(v[k]),4) for k in ('e','dv','dt')}

def question(j,p,history):
    obs=j.model.check(tuple(p['features']))
    evidence=dict(features=p['features'],alarm=p.get('guard','off'),error=obs['worst'],
                  J_risk_wait=brief(j.assess(p,'build')),last_attempt=history)
    return GUIDE+'\n'+canon(evidence)+'\nExplain a specific change in one short sentence.'
def queries(q,idea):
    context=q.rsplit('\n',1)[0]+'\nDiagnosis: '+idea.strip()
    return {k:context+'\n'+s+'\n'+FORMAT for k,s in zip(TYPES,(BF,GF))}
def quality(v):
    if not v['ok']:
        return (1,round(max(v['dv']/.5-1,v['dt']/50-1,0),6),round(v['e'],4))
    return (0,0.,round(v['e'],4))
def attempt(model,parent,raw,k):
    try:
        s=clean(raw)
        compile_line(s,k)
        if k=='basis':
            if s in parent['features']:raise ValueError('repeated')
            model.fit(tuple(parent['features'])+(s,))
        return dict(line=s)
    except ValueError as err:return dict(error=str(err))

def mix(parent,a,b):
    p=dict(parent)
    if a is not None:p['features']=parent['features']+[a]
    if b is not None:p['guard']=b
    return p

def grid(j,parent,batch):
    parsed={k:[{'line':None}]+[attempt(j.model,parent,v['raw'],k) for v in batch[k]] for k in TYPES}
    valid={k:[i for i,x in enumerate(seq) if 'line' in x] for k,seq in parsed.items()}
    matrix={}
    for i,b in product(valid['basis'],valid['guard']):
        p=mix(parent,parsed['basis'][i]['line'],parsed['guard'][b]['line'])
        v=j.assess(p,'build')
        matrix[i,b]=dict(row=i,col=b,version=idof(p),**{k:v[k] for k in ('e','dv','dt','ok')})
    winner=min(matrix,key=lambda ij:quality(matrix[ij]))
    i,b=winner
    leader=mix(parent,parsed['basis'][i]['line'],parsed['guard'][b]['line'])
    return parsed,matrix,leader,winner

def interventions(matrix):
    # Swap one source line and hold every valid complementary program fixed.
    pairs=[]
    for axis,kind in enumerate(TYPES):
        options=sorted(set(x[axis] for x in matrix if x[axis]>0))
        partners=sorted(set(x[1-axis] for x in matrix))
        for a,b in combinations(options,2):
            signs=[]
            for z in partners:
                l,r=((a,z),(b,z)) if axis==0 else ((z,a),(z,b))
                x,y=quality(matrix[l]),quality(matrix[r])
                signs.append(int(x<y)-int(y<x))
            nz=set(signs)-{0}
            n=sum(t!=0 for t in signs)
            why=('tie' if not n else 'reversal' if len(nz)>1 else 'thin' if n<2 else 'stable')
            rows=dict(kind=kind,left=a,right=b,partners=partners,signs=signs,support=n,reason=why)
            if why=='stable':
                rows.update(win=a if 1 in nz else b,lose=b if 1 in nz else a)
            pairs.append(rows)
    return pairs

def preference(arm,matrix,swaps):
    if arm=='fixed':return []
    pairs=[]
    if arm=='cross':
        for k in TYPES:
            eligible=[v for v in swaps if v['kind']==k and v['reason']=='stable']
            if eligible:
                v=max(eligible,key=lambda x:x['support'])
                pairs.append((k,v['win'],v['lose']))
    elif arm=='whole':
        joint=[x for x in matrix if min(x)>0]
        if joint:
            best=min(joint,key=lambda x:quality(matrix[x]))
            worst=max(joint,key=lambda x:quality(matrix[x]))
            if quality(matrix[best])!=quality(matrix[worst]):
                pairs=[(k,a,b) for k,a,b in zip(TYPES,best,worst) if a!=b]
    else:raise ValueError('arm')
    return [dict(kind=k,positive=a,negative=b) for k,a,b in pairs]

def make_examples(pairs,qs,batch):
    return [(v['kind'],qs[v['kind']],batch[v['kind']][v[key]-1]['tokens'])
            for v in pairs for key in ('positive','negative')]

def summarize(leader,matrix,win,parsed,swaps):
    bad=[v for v in matrix.values() if not v['ok']]
    return dict(winner=brief(matrix[win]),valid=len(matrix),violations=len(bad),
                worst_constraint=brief(max(bad,key=quality)) if bad else None,
                errors=[x['error'] for typ in TYPES for x in parsed[typ] if 'error' in x][:3],
                rank_reversals=sum(v['reason']=='reversal' for v in swaps))

def check_codes(batch):
    if set(batch)!=set(TYPES):raise ValueError('fields')
    for k,seq in batch.items():
        if len(seq)!=K:raise ValueError(k)
        for x in seq:
            if not isinstance(x['raw'],str) or not isinstance(x['tokens'],list) or len(x['tokens'])>48:
                raise ValueError('completion')
def check_snapshot(w):
    if len(w)!=8:raise ValueError('weight count')
    for layer in (26,27):
        for proj,width in [('q',1536),('v',256)]:
            key=f'{layer}_{proj}_proj_'
            if w[key+'A'].shape!=(4,1536) or w[key+'B'].shape!=(width,4):raise ValueError('adapter dimensions')
    return fingerprint(w)

def save_adapter(src,w):
    h=check_snapshot(w)
    f=src/'adapters'/(h+'.npz')
    f.parent.mkdir(exist_ok=True,parents=True)
    if not f.exists():np.savez_compressed(f,**w)
    if check_snapshot(arrays(f))!=h:raise ValueError('snapshot collision')
    return h

def checked_adapter(src,h):
    if len(h)!=64 or any(c not in '0123456789abcdef' for c in h):raise ValueError('bad model id')
    w=arrays(src/'adapters'/(h+'.npz'))
    if check_snapshot(w)!=h:raise ValueError('adapter data changed')
    return w

def verify_update(pairs,start,end,stat):
    if (start==end)!= (not pairs):raise ValueError('update did not correspond to preferences')
    if any(len(stat[k])!=len(pairs) for k in ('start','finish')):raise ValueError('logp rows')
    if len(stat['loss'])!=(2 if pairs else 0):raise ValueError('step count')
    if pairs and abs(stat['loss'][0]-math.log(2))>1e-5:raise ValueError('initial log odds')
    if any(not math.isfinite(a) for field in ('start','finish') for row in stat[field] for a in row):raise ValueError('nonfinite logp')
    if pairs and (len(stat['grad_norm'])!=2 or min(stat['grad_norm'])<=0):raise ValueError('missing gradient')

def trajectory(src,j,arm,r,writer=None,replay=False):
    if writer:
        writer.reset(90500+r)
        h=save_adapter(src,writer.snapshot())
    else:
        h=load(src/'rounds'/f'{arm}_{r}_1.json')['before']
    w=checked_adapter(src,h)
    if any(np.any(v) for k,v in w.items() if k.endswith('_B')):raise ValueError('initial B not zero')
    parent=INIT
    history=None
    paths=[BASE,INIT];records=[]
    for t in range(1,STEPS+1):
        file=src/'rounds'/f'{arm}_{r}_{t}.json'
        seed=515000+100*r+2*t
        q=question(j,parent,history)
        existing=replay or file.exists()
        if existing:
            old=load(file)
            if (q,h)!=(old['query'],old['before']):raise ValueError('wrong parent model or feedback '+file.name)
            idea=old['diagnosis'];batch=old['batch']
        else:
            if fingerprint(writer.snapshot())!=h:raise ValueError('adapter mismatch')
            idea=writer.batch([(q,'Diagnosis:')],42,seed)[0]
        qs=queries(q,idea['raw'])
        if not existing:batch=writer.code(qs,seed+1)
        check_codes(batch)
        parsed,matrix,leader,win=grid(j,parent,batch)
        swaps=interventions(matrix)
        pairs=preference(arm,matrix,swaps)
        examples=make_examples(pairs,qs,batch)
        if existing:
            stat=old['training']
            new=old['after']
            w=checked_adapter(src,new)
            if writer:writer.restore(w)
        else:
            stat=writer.learn(examples)
            new=save_adapter(src,writer.snapshot())
        verify_update(pairs,h,new,stat)
        history=summarize(leader,matrix,win,parsed,swaps)
        rec=dict(arm=arm,rep=r,step=t,seed=seed,before=h,after=new,parent=parent,
                 system=SYS,query=q,diagnosis=idea,queries=qs,batch=batch,parsed=parsed,
                 matrix=list(matrix.values()),interventions=swaps,preference=pairs,training=stat,
                 winning_cell=list(win),leader=leader,weights=j.model.fit(tuple(leader['features'])),feedback=history)
        if existing:assert_same(rec,old,file)
        else:dump(file,rec)
        records.append(rec)
        if leader!=parent:paths.append(leader)
        parent,h=leader,new
        print(arm,r,t,'valid',len(matrix),'pairs',len(pairs),'cell',win,'dev',round(matrix[win]['e'],2),'model',h[:9],flush=True)
    val=[dict(policy=p,metrics=j.assess(p,'select')) for p in paths]
    final=min((a for a in val if a['metrics']['ok']),key=lambda a:a['metrics']['e'])['policy']
    return dict(arm=arm,rep=r,validation=val,winner=final,adapter=h),records

def generate(src,path=None,replay=False,grammar=False):
    m=Estimator(REFERENCE)
    j=Judge(m)
    verify_fit()
    writer=None
    if not replay:
        from .grammar import GrammarWriter
        writer=(GrammarWriter if grammar else OnlineWriter)(path)
        dest=src/'model.json'
        if dest.exists():assert_same(writer.info,load(dest),dest)
        else:dump(dest,writer.info)
    steps=[];frozen=[]
    for r in range(REPS):
        for arm in ARMS:
            sel,rows=trajectory(src,j,arm,r,writer,replay)
            steps.extend(rows);frozen.append(sel)
    f=src/'frozen.json'
    if replay:assert_same(frozen,load(f),f)
    else:dump(f,frozen)
    print('PASS: 45 rounds; validation selection complete.',flush=True)
    return frozen,steps
