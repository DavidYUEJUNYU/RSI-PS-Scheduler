"""Sequential search, isolated validation and paired testing. No per-token queries to an LLM."""
from .sim import (simulate, SEEDS, SCENES, ALT, THR, ROOT, CAL, PROFILE, PS, prefill,
                  decode, BASE, FIXED, legal, arrivals)
from .agent import ARMS, MENU, LocalAgent, prompt, feedback, parse
import json, csv, hashlib, platform, sys
from pathlib import Path
from functools import lru_cache
from statistics import mean
import numpy as np

SC=SCENES[:4]
def dump(file, data):
    file.parent.mkdir(exist_ok=True,parents=True)
    file.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def save_csv(p,rows):
    p.parent.mkdir(exist_ok=True,parents=True)
    with p.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def load(file):
    return json.loads(file.read_text(encoding='utf-8'))
def canon(d):
    return json.dumps(d,sort_keys=True,separators=(',',':'))
def idof(d):
    return hashlib.sha256(canon(d).encode()).hexdigest()[:12]
@lru_cache(None)
def run_cached(cfg,scene,seed,identical):
    return simulate(json.loads(cfg),scene,seed,identical)
def sim(p,scene,seed,identical=False):
    return run_cached(canon({**p,'focus':'energy'} if isinstance(p,dict) else p),scene,seed,identical)
def feasible(m,risk_tol=.5,tt_tol=50):
    return m['dv']<=risk_tol+1e-10 and m['dt']<=tt_tol+1e-10 and m['complete']
def evaluate(p,split,uniform=False,mode='main',scenes=SC):
    rows=[]
    for scene in scenes:
        xs=[sim(p,scene,s,uniform) for s in SEEDS[split]]
        bs=[sim(BASE,scene,s) for s in SEEDS[split]]
        diff=[100*mean(a['alt'][mode][g]-b['alt'][mode][g] for a,b in zip(xs,bs)) for g in range(4)]
        rows.append(dict(load=scene,e=round(mean(a['e'] for a in xs),6),
                     dv=round(max(diff),8),dt=round(mean(a['tt']-b['tt'] for a,b in zip(xs,bs)),6),
                     busy=round(mean(a['busy'] for a in xs),3),
                     dg=[round(x,5) for x in diff],
                     peak=max((a['peak'] for a in xs),key=lambda x:x[0]),
                     complete=all(a['n']==a['completed'] for a in xs)))
    m=dict(e=mean(x['e'] for x in rows),dv=max(x['dv'] for x in rows),
           dt=max(x['dt'] for x in rows),complete=all(x['complete'] for x in rows),scenes=rows)
    m['ok']=feasible(m)
    return m

def tournament(old,oldscore,entries):
    valid=[(x['dev']['e'],i) for i,x in enumerate(entries)
           if x['dev']['ok'] and x['dev']['e']<oldscore['e']-1e-6]
    best=min(valid)[1] if valid else -1
    for i,x in enumerate(entries):
        q=x['dev']
        x['decision']=('accept' if i==best else 'constraints' if not q['ok'] else
                       'no_gain' if q['e']>=oldscore['e']-1e-6 else 'dominated')
    return (entries[best]['policy'], entries[best]['dev']) if best>=0 else (old,oldscore)

def trajectory(arm,trial,folder,model=None,replay=False):
    init=evaluate(BASE,'dev')
    hist=[]; log=[]; survivors=[BASE]
    p=BASE; cur=init
    for t in range(1,6):
        prior=p
        blind=arm in ('blind','random')
        f=feedback(BASE,init,[]) if blind else feedback(p,cur,hist)
        query='' if arm=='random' else prompt(f)
        seed=200000+100*trial+t
        filename=folder/'logs'/f'{arm}_{trial}_{t}.json'
        if replay:
            saved=load(filename)
            if saved['query']!=query:
                raise ValueError(f'Feedback mismatch {filename}')
            scores=saved['logits']
        elif arm=='random':
            scores=[[[0.]*len(v) for v in MENU.values()] for _ in range(2)]
        else:
            scores=model.logits(query,seed)
        props=parse(scores,seed,arm)
        assert len(props)==2 and all(map(legal,props))
        entries=[dict(policy=q,dev=evaluate(q,'dev'),diff={k:[f['parent'][k],z] for k,z in q.items() if f['parent'][k]!=z}) for q in props]
        p,cur=tournament(p,cur,entries)
        if p!=prior:survivors.append(p)
        hist.append([dict(policy=x['policy'],e=round(x['dev']['e'],2),dv=round(x['dev']['dv'],4),
                          dt=round(x['dev']['dt'],2),outcome=x['decision']) for x in entries])
        rec=dict(arm=arm,replica=trial,round=t,seed=seed,parent=prior,context=f,query=query,logits=scores,
                 entries=entries,after=p,incumbent=cur['e'],version=idof(p))
        if replay:
            if canon(rec)!=canon(saved):raise AssertionError('Replay mismatch '+filename.name)
        else:dump(filename,rec)
        log.append(rec)
    # Validation is used once per trial after the entire trajectory, never for proposals.
    val=[dict(policy=q,val=evaluate(q,'val')) for q in survivors]
    winner=min((x for x in val if x['val']['ok']),key=lambda x:x['val']['e'])['policy']
    print(arm,trial,'dev',round(cur['e'],1),'chosen',winner,flush=True)
    return dict(arm=arm,trial=trial,validation=val,chosen=winner),log

def calibrate():
    rows=[]
    for x in PROFILE:
        b,L=int(x['concurrency']),int(x['prompt_len'])
        real=float(x['tbt_p50_ms'])
        z=decode(b,b*(L+64))
        rows.append(dict(prompt=L,b=b,measured_decode=real,predicted_decode=z,
                         rel_pct=100*abs(z-real)/real,observed_ttft=float(x['ttft_p50_ms']),
                         isolated_prefill=prefill(L)))
    return rows

def generate(folder,modelpath=None,replay=False):
    model=None if replay else LocalAgent(modelpath)
    if not replay:
        dump(folder/'logs'/'model.json',dict(**model.info,python=platform.python_version(),numpy=np.__version__))
    frozen=[]; logs=[]
    for arm in ARMS:
        for rep in range(3):
            val,rec=trajectory(arm,rep,folder,model,replay)
            frozen.append(val);logs+=rec
    dest=folder/'logs'/'freeze.json'
    if replay:
        if canon(frozen)!=canon(load(dest)):raise ValueError('Validation mismatch')
    else:dump(dest,frozen)
    return frozen,logs

def compare(folder,frozen,logs):
    out=folder/'results'
    methods={'rr':[('rr',False)],'base':[(BASE,False)],'fixed':[(FIXED,False)]}
    for arm in ARMS:methods[arm]=[(x['chosen'],False) for x in frozen if x['arm']==arm]
    methods['uniform']=[(q,True) for q,_ in methods['rsi']]
    rows=[]; margins=[]; summary={}
    for name,versions in methods.items():
        cells={}
        for r,(p,u) in enumerate(versions):
            for s in SCENES:
                for i in SEEDS['test']:
                    a=sim(p,s,i,u);cells[r,s,i]=a
                    row=dict(method=name,rep=r,version=idof(p),load=s,seed=i)
                    row.update({k:v for k,v in a.items() if k not in ('peak','risk','groups','alt','sent')})
                    row.update({f'g{g+1}':100*v for g,v in enumerate(a['risk'])})
                    row.update({f'n{g+1}':v for g,v in enumerate(a['groups'])})
                    rows.append(row)
            for alt in ALT:
                m=evaluate(p,'test',u,alt)
                margins.append(dict(method=name,rep=r,metric=alt,e=m['e'],dv=m['dv'],dt=m['dt'],
                       pass_25=feasible(m,.25,25),pass_50=m['ok'],pass_100=feasible(m,1,100),
                       pass_r25=feasible(m,.25,50),pass_t25=feasible(m,.5,25)))
        summary[name]={}
        for label,scenes in [('main',SC)]+[(s,[s]) for s in SCENES]:
            xs=[v for (r,s,i),v in cells.items() if s in scenes]
            avg={k:mean(x[k] for x in xs) for k in ['e','tt','tt50','p50','p95','p99','busy','throughput']}
            avg['v']=[100*mean(x['risk'][g] for x in xs) for g in range(4)]
            avg['seed_e']=[mean(v['e'] for (r,s,i),v in cells.items() if i==seed and s in scenes) for seed in SEEDS['test']]
            avg['runs']=[mean(v['e'] for (r,s,i),v in cells.items() if r==rep and s in scenes) for rep in range(len(versions))]
            avg['sd_seed']=float(np.std(avg['seed_e'],ddof=1))
            summary[name][label]=avg
    for key,labels in summary.items():
        for label,v in labels.items():
            for sel in ['base','blind','random','fixed']:
                ref=summary[sel][label]
                a=np.array(ref['seed_e']);b=np.array(v['seed_e'])
                idx=np.random.default_rng(917).integers(0,10,size=(10000,10))
                dist=100*(1-b[idx].mean(1)/a[idx].mean(1))
                v['vs_'+sel]=[100*(1-v['e']/ref['e']),*np.percentile(dist,[2.5,97.5]).tolist()]
    track=[]
    for rec in logs:
        for k,x in enumerate(rec['entries']):
            track.append(dict(method=rec['arm'],rep=rec['replica'],t=rec['round'],candidate=k+1,
                    proposed=x['dev']['e'],dv=x['dev']['dv'],dt=x['dev']['dt'],outcome=x['decision'],
                    chosen_e=rec['incumbent'],**x['policy']))
    audit=[]
    simulate(methods['rsi'][0][0],'burst',100,audit=audit)
    save_csv(out/'dispatch_example.csv',[dict(zip(['id','arrival_ms','prompt','group','destination','load0','load1','load2','load3'],x)) for x in audit])
    save_csv(out/'calibration.csv',calibrate())
    save_csv(out/'test.csv',rows);save_csv(out/'sensitivity.csv',margins);save_csv(out/'trials.csv',track)
    dump(out/'summary.json',summary)
    dump(out/'initial.json',evaluate(BASE,'dev'))
    return summary
