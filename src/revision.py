"""Separate admission of an empirical feature and a deployable controller."""
import json,sys,hashlib,time,platform
from pathlib import Path
from functools import lru_cache
from .author import START,SYS,ask,code_prompt,Writer
from .programs import *
from .experiment import dump,load,save_csv,canon
from .forks import collect

ARMS=('feedback','inherit','independent')
NREP=3
STEPS=5
INIT=policy((),START)
def prompt_for(arm,t,features,leader,quality,history):
    lines=['Additional features: '+str(list(features)),
           'Current challenger expression: '+leader.get('score',START),
           'Constraints by scene: P95 delay increase <=50 ms, extra gap risk <=0.50 percentage points.']
    if arm=='feedback' and t>1:
        case=quality['worst']
        lines.extend(['Worst regression example (order gain, delay, harm): '+canon(case),
                      'Use this residual and last round outcomes to propose an improvement. Try a new interaction.',
                      'Last round: '+canon(history[-1])])
    else:
        lines.append('Improve benefit at light load while respecting constraints. Try a contextual change.')
    return ask('\n'.join(lines))
def model_step(m,parent,responses):
    start=m.check(parent)['loss']
    checks=[]
    for item in responses:
        try:
            b=clean(item['basis']['raw'])
            if b in parent:raise ValueError('repeat')
            candidate=parent+(b,)
            loss=m.check(candidate)['loss']
            checks.append(dict(basis=b,loss=loss,status='not_better' if loss>=start-1e-8 else 'runner_up'))
        except ValueError as e:
            checks.append(dict(error=str(e),status='invalid_feature'))
    best=min([(v['loss'],i) for i,v in enumerate(checks) if v['status']=='runner_up'],default=None)
    if best is not None:
        win=checks[best[1]]
        win['status']='add'
        parent=parent+(win['basis'],)
    return parent,checks

def choose(j,candidates,split):
    pool=[dict(policy=p,metrics=j.assess(p,split)) for p in candidates]
    best=min((x for x in pool if x['metrics']['ok']),key=lambda x:x['metrics']['e'])
    return dict(winner=best['policy'],candidates=pool)
def control_step(j,leader,features,responses):
    checks=[]
    for item in responses:
        try:
            s=clean(item['score']['raw'])
            compile_line(s,'score')
            p=policy(features,s)
            v=j.assess(p,'dev')
            checks.append(dict(policy=p,metrics=v,status='constraints' if not v['ok'] else 'no_gain'))
        except ValueError as e:
            checks.append(dict(error=str(e),status='invalid_code'))
    current=j.assess(leader,'dev')
    pairs=[(r['metrics']['e'],i) for i,r in enumerate(checks) if r['status']=='no_gain' and
           r['metrics']['e']<current['e']-1e-6]
    if pairs:
        chosen=min(pairs)[1]
        for _,k in pairs:checks[k]['status']='deploy' if k==chosen else 'runner_up'
        leader=checks[chosen]['policy']
    return leader,checks
def digest(basis,scores):
    notes=[]
    for a,b in zip(basis,scores):
        d=dict(feature=a.get('basis',a.get('error')),feature_result=a['status'])
        if 'loss' in a:d['loss']=round(a['loss'],6)
        if 'policy' in b:
            v=b['metrics']
            d.update(challenger=b['policy']['score'],J=round(v['e'],2),risk_pp=round(v['dv'],3),
                     delay_ms=round(v['dt'],1),outcome=b['status'],
                     delay_scene=max(v['scenes'],key=lambda x:x['dt'])['scene'],
                     risk_scene=max(v['scenes'],key=lambda x:x['dv'])['scene'])
        else:d.update(error=b['error'])
        notes.append(d)
    return notes
def assert_same(record,saved,path):
    if canon(record)!=canon(saved):raise ValueError('Mismatch '+str(path))

def trajectory(j,folder,arm,r,writer=None,replay=False):
    m=j.model
    parent=()
    history=[]
    pool=[BASE,INIT]
    leader=choose(j,pool,'dev')['winner']
    rounds=[]
    for t in range(1,STEPS+1):
        seed=420000+100*r+2*t
        inp=() if arm=='independent' else parent
        prior=INIT if arm=='independent' else leader
        info=m.check(inp)
        q=prompt_for(arm,t,inp,prior,info,history)
        dest=folder/'rounds'/f'{arm}_{r}_{t}.json'
        rid=hashlib.sha256((SYS+q+str(seed)).encode()).hexdigest()
        if replay or dest.exists():
            saved=load(dest)
            if saved['query']!=q or saved['id']!=rid:raise ValueError('Unexpected parent or feedback '+str(dest))
            proposals=saved['responses']
        else:
            proposals=writer(q,seed)
        assert len(proposals)==2
        prompts=[{k:code_prompt(q,rsp['idea']['raw'].strip(),k) for k in ('basis','score')} for rsp in proposals]
        feats,basis=model_step(m,inp,proposals)
        next_leader,scores=control_step(j,leader,feats,proposals)
        if next_leader!=leader:pool.append(next_leader)
        history.append(digest(basis,scores))
        parent=feats
        rec=dict(id=rid,arm=arm,rep=r,step=t,seed=seed,system=SYS,query=q,code_prompts=prompts,
                 responses=proposals,features_before=inp,score_before=leader,probe_before=info,
                 basis_trials=basis,features_after=feats,weights=m.fit(feats),probe_after=m.check(feats),
                 program_trials=scores,leader=next_leader,dev=j.assess(next_leader,'dev'),feedback=history[-1])
        if replay or dest.exists():assert_same(rec,saved,dest)
        else:dump(dest,rec)
        rounds.append(rec)
        leader=next_leader
        print(arm,r,t,'features',len(feats),'probe',m.check(feats)['loss'],'dev',round(rec['dev']['e'],2),
              [x['status'] for x in scores],flush=True)
    # Do not confuse the final predictive model with the one in the selected controller.
    best=min([()]+[tuple(rec['features_after']) for rec in rounds],key=lambda v:m.check(v)['loss'])
    return dict(arm=arm,rep=r,predictor=best,**choose(j,pool,'val')),rounds

def grid(j):
    # Effective coefficients after blending, not raw challenger coefficients.
    pool=[BASE,INIT]
    rows=[]
    for p in (1.75,2.,2.25,2.5,2.75):
        for h in (1.75,2.25):
            s=f'gain - {4*p-6} * delay - {4*h-6} * harm'
            a=policy((),s)
            m=j.assess(a,'dev')
            rows.append(dict(policy=a,dev=m))
            if m['ok'] and m['e']<j.assess(pool[-1],'dev')['e']:pool.append(a)
    return dict(arm='grid',rep=0,**choose(j,pool,'val'),grid=rows)
def prepare(folder,split,replay):
    f=folder/'forks'/(split+'.csv')
    rows=collect(split)
    if replay:
        existing=readrows(f)
        if len(rows)!=len(existing):raise ValueError(split+' length')
        for a,b in zip(rows,existing):
            for k,v in a.items():
                if k=='scene':
                    if v!=b[k]:raise ValueError('scene')
                elif abs(float(b[k])-v)>1e-8 or not math.isfinite(float(b[k])):raise ValueError('label '+k)
    else:save_csv(f,rows)
def search(folder,path=None,replay=False):
    for split in ('fit','probe'):prepare(folder,split,replay)
    j=Judge(Estimator(folder))
    log=folder/'model.json'
    if replay:writer=None
    else:
        gen=Writer(path)
        if log.exists():assert_same(gen.info,load(log),log)
        else:dump(log,gen.info)
        writer=lru_cache(None)(gen.write)
    records=[];frozen=[]
    for arm in ARMS:
        for r in range(NREP):
            sel,rounds=trajectory(j,folder,arm,r,writer,replay)
            records.extend(rounds)
            frozen.append(sel)
    frozen.append(grid(j))
    assert len(records)==45
    f=folder/'frozen.json'
    if replay:assert_same(frozen,load(f),f)
    else:dump(f,frozen)
    print('Verified 45 rounds, 90 feature and 90 controller proposals. Validation frozen.',flush=True)
    return frozen,records
