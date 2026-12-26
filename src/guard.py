"""Post-diagnostic repair on new streams. Does not import or read Phase A test results."""
from .author import Writer,SYS
from .programs import Judge,Estimator,clean,compile_line,SPLITS,readrows
from .revision import assert_same
from .sim import ROOT,BASE,SCENES
from .experiment import load, dump, save_csv, canon, idof
from .benchmark import paired, group_versions
from reproduce import same
from pathlib import Path
import argparse
from statistics import mean
from functools import lru_cache

SPLITS.update(repair=range(60,66),confirm=range(500,520))
DESC="""Write a congestion alarm that protects a learned GPU scheduler during traffic surges. A high numeric alarm >=0.5 forces least-loaded routing. Below 0.5 keep the learned energy-saving scheduler. Avoid always overriding at low demand. Only past and present observations are available. pressure=total load/64, peak=highest single GPU load/16, floor=lowest load/16, queue=total queued/16, fast=arrivals in last second/20, slow=arrivals in last five seconds/100, spread=peak minus floor. Values can exceed one. Current request included. Objectives in order: meet scene mean risk increase <=0.5 percentage points and P95 extra delay <=50 ms, minimize number of burst traces with P95 delay increase >50 ms, then minimize energy. Avoid copying a rejected alarm."""
def prompt(p,history):
    text=DESC+'\nExisting dispatch code: '+p['score']+'\n'
    text+='Current and latest trials: '+canon(history)
    return text+'\nExplain a concrete fix in one short sentence.'
def guard_prompt(q,i):
    return q.rsplit('\n',1)[0]+'\nIdea: '+i+'\nFinish ONE line of Python to predict congestion. Write a new numeric expression with ONLY pressure, peak, floor, queue, fast, slow, spread, decimal numbers, + - * / min max abs and parentheses. Output a number relative to threshold 0.5. End at a newline.'
def propose(w,q,seed):
    ideas=w.batch([(q,'Diagnosis:')]*2,42,seed)
    prompts=[(guard_prompt(q,x['raw'].strip()),'alarm =') for x in ideas]
    code=w.batch(prompts,48,seed+1)
    return [dict(idea=a,code=b,code_prompt=c[0]) for a,b,c in zip(ideas,code,prompts)]
def assess(j,p,split):
    q=j.assess(p,split)
    diffs=[j.trace(p,'burst',t)['tt']-j.trace(BASE,'burst',t)['tt'] for t in SPLITS[split]]
    excess=max(0.,q['dv']/.5-1,q['dt']/50-1)
    return dict(alarm=p.get('guard','off'),e=round(q['e'],6),risk_pp=q['dv'],delay_ms=q['dt'],
                burst_violations=sum(x>50 for x in diffs),burst_max=round(max(diffs),5),
                ok=q['ok'],overrun=round(excess,8))
def order(q):
    return int(not q['ok']),q['overrun'],q['burst_violations'],q['e']
def fix(src,path=None,replay=False):
    p_list=[z['winner'] for z in load(src/'frozen.json') if z['arm']=='feedback']
    j=Judge(Estimator(src))
    if not replay:
        w=Writer(path)
        assert_same(w.info,load(src/'model.json'),'local model config')
        generate=lru_cache(None)(lambda q,s:propose(w,q,s))
    folder=src/'repair'
    final={}
    for arm in ['repair','fresh']:
        final[arm]=[]
        for rep,init in enumerate(p_list):
            p=init
            first=assess(j,p,'repair')
            inc=first
            last=[]
            for step in range(1,4):
                seed=822000+100*rep+2*step
                q=prompt(init,[first] if arm=='fresh' else [inc]+last)
                f=folder/'rounds'/f'{arm}_{rep}_{step}.json'
                if replay or f.exists():
                    saved=load(f)
                    assert_same(q,saved['query'],f)
                    responses=saved['responses']
                else:responses=generate(q,seed)
                assert len(responses)==2
                current=p
                prior=inc
                last=[]
                for v in responses:
                    assert_same(v['code_prompt'],guard_prompt(q,v['idea']['raw'].strip()),f)
                    try:
                        line=clean(v['code']['raw'])
                        compile_line(line,'guard')
                        cand=dict(init,guard=line)
                        metrics=assess(j,cand,'repair')
                        if order(metrics)<order(inc):p,inc=cand,metrics
                        last.append(metrics)
                    except ValueError as exc:last.append(dict(error=str(exc)))
                rec=dict(arm=arm,rep=rep,round=step,seed=seed,system=SYS,query=q,before=current,
                         metrics_before=prior,responses=responses,checks=last,after=p,metrics_after=inc)
                if replay or f.exists():assert_same(rec,saved,f)
                else:dump(f,rec)
                print(arm,rep,step,inc,flush=True)
            final[arm].append(p)
    ff=folder/'frozen.json'
    if replay:assert_same(final,load(ff),ff)
    else:dump(ff,final)
    return final

def confirm(src,out,replay):
    folder=src/'repair'
    m=Estimator(src)
    j=Judge(m)
    a=group_versions(m,load(src/'frozen.json'))
    groups={k:a[k] for k in ['base','old_rsi','anchor','quadratic','grid','feedback','inherit','independent']}
    groups['hand']=[dict(p,guard='pressure') for p in a['feedback']]
    groups.update(load(folder/'frozen.json'))
    summary={};scores=[];rows=[]
    for arm,policies in groups.items():
        for r,p in enumerate(policies):
            v=assess(j,p,'confirm')
            shift=j.assess(p,'confirm',['shift'])
            scores.append(dict(arm=arm,rep=r,version=idof(p),**v,shift_ok=shift['ok'],shift_e=shift['e']))
            for sc in SCENES:
                for seed in SPLITS['confirm']:
                    x=j.trace(p,sc,seed)
                    b=j.trace(BASE,sc,seed)
                    dv=max(100*(i-k) for i,k in zip(x['risk'],b['risk']))
                    dt=x['tt']-b['tt']
                    rows.append(dict(arm=arm,rep=r,version=idof(p),load=sc,seed=seed,
                                     n=x['n'],completed=x['completed'],e=x['e'],tt=x['tt'],energy=x['energy'],
                                     dv=dv,dt=dt,fail=int(dv>.5 or dt>50),**{'risk'+str(k+1):v*100 for k,v in enumerate(x['risk'])}))
        ss=[v for v in scores if v['arm']==arm]
        rr=[v for v in rows if v['arm']==arm and v['load']!='shift']
        summary[arm]=dict(ok=sum(int(z['ok']) for z in ss),total=len(ss),e=mean(z['e'] for z in rr),
                          runs=[z['e'] for z in ss],delay=max(z['delay_ms'] for z in ss),risk=max(z['risk_pp'] for z in ss),
                          burst_fail=sum(z['burst_violations'] for z in ss),all_fail=sum(z['fail'] for z in rr),
                          shift_ok=sum(z['shift_ok'] for z in ss),pooled=1000*sum(z['energy'] for z in rr)/(128*sum(z['n'] for z in rr)),
                          seeds=[mean(z['e'] for z in rr if z['seed']==s) for s in SPLITS['confirm']])
        print('confirmed',arm,summary[arm]['ok'],summary[arm]['e'],flush=True)
    for name,s in summary.items():
        for ref,v in summary.items():s['vs_'+ref]=paired(v['seeds'],s['seeds'])
    target=out/'repair'
    for k,v in [('test',rows),('scores',scores)]:save_csv(target/(k+'.csv'),v)
    dump(target/'summary.json',summary)
    if replay:
        for name in ('summary.json','test.csv','scores.csv'):
            fn=load if name.endswith('json') else readrows
            if not same(fn(folder/name),fn(target/name)):raise ValueError('Mismatch '+name)
    print('PASS repair: 18 rounds, 36 alarm proposals and',len(rows),'test records')

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('mode',choices=['generate','confirm','replay'])
    a.add_argument('--source',type=Path,default=ROOT/'evolution')
    a.add_argument('--out',type=Path,default=ROOT/'replay'/'v2')
    a.add_argument('--model-dir',type=Path)
    args=a.parse_args()
    if args.mode=='generate':
        if not args.model_dir or (args.source/'repair'/'frozen.json').exists():a.error('need local model and unsealed target')
        fix(args.source,args.model_dir)
    elif args.mode=='confirm':confirm(args.source,args.source,False)
    else:
        if args.out.resolve()==args.source.resolve():a.error('separate --out required')
        fix(args.source,replay=True)
        confirm(args.source,args.out,True)
