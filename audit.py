"""Generate a paper audit, without making a new tuning decision.

Usage: python audit.py --out audit_run
Uses only the Python standard library and NumPy. No torch dependency.
"""
import argparse
from pathlib import Path
from collections import Counter
from statistics import mean
import csv
import json

from src.sim import SCENES, SEEDS, THR, ROOT, BASE, simulate, NOUT, CAP, prefill, decode
from src.experiment import load, save_csv, dump, idof, evaluate
from src.agent import ARMS

def paper_metrics(folder, dest):
    """Alternative workload weighting and matched contrasts, without refitting."""
    def read(name):
        with (folder/'results'/name).open(encoding='utf-8',newline='') as src:
            return list(csv.DictReader(src))
    data=[x for x in read('test.csv') if x['load']!='shift']
    assert all(x['completed']==x['n'] for x in data)
    summary=load(folder/'results'/'summary.json')
    sens=[x for x in read('sensitivity.csv') if x['metric']=='main']
    rows=[]
    pooled={}
    for method,record in summary.items():
        members=[x for x in data if x['method']==method]
        pooled[method]=1000*sum(float(x['energy']) for x in members)/(NOUT*sum(int(x['n']) for x in members))
        m=record['main']
        assert abs(m['e']-mean(float(x['e']) for x in members))<1e-8
        per_version=[x for x in sens if x['method']==method]
        rows.append(dict(method=method,macro_j_per_1k=m['e'],pooled_j_per_1k=pooled[method],
                         saving_pct=m['vs_base'][0],ci_low=m['vs_base'][1],ci_high=m['vs_base'][2],
                         mean_ttft95_ms=m['tt'],mean_tbt99_ms=m['p99'],fastest_pct=m['v'][0],
                         max_extra_pp=max(float(x['dv']) for x in per_version),
                         max_extra_ttft95_ms=max(float(x['dt']) for x in per_version),
                         passed=sum(x['pass_50']=='True' for x in per_version),versions=len(per_version)))
    save_csv(dest/'tables_5_6.csv',rows)
    counts={s:sum(int(x['n']) for x in data if x['method']=='base' and x['load']==s) for s in SCENES[:4]}
    gap={s:summary['base'][s]['e']-summary['rsi'][s]['e'] for s in counts}
    trials=read('trials.csv')
    paired=[]
    def pairs(arm):
        return {(x['rep'],x['t'],x['candidate']):x for x in trials if x['method']==arm}
    rsi,blind=pairs('rsi'),pairs('blind')
    assert rsi.keys()==blind.keys() and len(rsi)==30
    for k in sorted(rsi):
        diff=[f for f in ('cap','length','rank','risk') if rsi[k][f]!=blind[k][f]]
        paired.append(dict(rep=k[0],t=k[1],candidate=k[2],changed_fields=' '.join(diff),changed=int(bool(diff)),
                      rsi=rsi[k]['outcome'],blind=blind[k]['outcome']))
    save_csv(dest/'paired_proposals.csv',paired)
    # Post-hoc check of individual traces, separate from the predeclared mean-by-scenario gate.
    reference={(x['seed'],x['load']):x for x in data if x['method']=='base'}
    tails=[]
    for x in data:
        if x['method']!='rsi':continue
        b=reference[x['seed'],x['load']]
        assert x['n']==b['n']
        delta=float(x['tt'])-float(b['tt'])
        dv=max(float(x[g])-float(b[g]) for g in ['g1','g2','g3','g4'])
        tails.append(dict(rep=x['rep'],load=x['load'],seed=x['seed'],ttft95_delta_ms=delta,
                          max_extra_pp=dv,exceeds_single_trace=int(delta>50 or dv>.5)))
    save_csv(dest/'trace_deltas.csv',tails)
    return dict(requests_per_scene=counts,requests_per_version=sum(counts.values()),
                macro_gap_by_scene=gap, low_share_pct=100*gap['low']/sum(gap.values()) if sum(gap.values()) else None,
                pooled_j_per_1k=pooled,pooled_savings_pct=100*(1-pooled['rsi']/pooled['base']),
                different_action_pairs=sum(x['changed'] for x in paired),
                trace_exceptions=[x for x in tails if x['exceeds_single_trace']],
                single_gap_bound_ms=prefill(1024)+decode(CAP,CAP*(1024+NOUT)))

def audit(folder, dest):
    frozen=load(folder/'logs/freeze.json')
    analysis={}
    versions=[]
    for arm in ARMS:
        chosen=[x['chosen'] for x in frozen if x['arm']==arm]
        assert len(chosen)==3
        recs=[[load(folder/'logs'/f'{arm}_{r}_{t}.json') for t in range(1,6)] for r in range(3)]
        entries=[x for seq in recs for rec in seq for x in rec['entries']]
        actions=set()
        for rep,seq in enumerate(recs):
            parent=BASE
            for rec in seq:
                assert rec['parent']==parent
                if arm in ('blind','random'):
                    assert rec['context']['parent']==BASE and not rec['context']['last_rounds']
                else:
                    assert rec['context']['parent']==parent
                parent=rec['after']
                for e in rec['entries']:
                    assert e['dev']['ok'] or e['decision']=='constraints'
                    actions.add(tuple(e['policy'][k] for k in ['cap','length','risk','rank']))
                versions.append({'method':arm,'rep':rep,'t':rec['round'],'context':idof(rec['context']['parent']),
                            'focus':rec['context']['diagnosis'],'worst':rec['context']['worst']['load'],
                            'before':idof(rec['parent']),'after':idof(parent),'dev_e':rec['incumbent'],
                            'accepted':int(parent!=rec['parent']),'test_version':idof(chosen[rep])})
        analysis[arm]=dict(distinct_actions=len(actions),decisions=dict(Counter(x['decision'] for x in entries)),
            focus_switches=sum(int(r['parent']['focus']!=r['after']['focus']) for seq in recs for r in seq),
            validation_ids=[idof(p) for p in chosen])
    save_csv(dest/'versions.csv',versions)
    traces=[]
    for arm in ('rsi','blind','random','fixed_focus'):
        for j,version in enumerate(x['chosen'] for x in frozen if x['arm']==arm):
            for scene in SCENES:
                result=evaluate(version,'test',scenes=[scene])['scenes'][0]
                traces.append(dict(arm=arm,rep=j,scene=scene,e=result['e'],dtt=result['dt'],maxdv=result['dv'],
                       **{f'dg{g+1}':dv for g,dv in enumerate(result['dg'])}))
    save_csv(dest/'bounds.csv',traces)
    # Locate the first routing divergence from the previous accepted version
    # on the predeclared low-load development trajectory.
    diffs=[]
    routes=[]
    for rep in range(3):
        for t in range(1,6):
            rec=load(folder/'logs'/f'rsi_{rep}_{t}.json')
            if rec['parent']==rec['after']:continue
            before,after=[],[]
            a=simulate(rec['parent'],'low',0,audit=before)
            b=simulate(rec['after'],'low',0,audit=after)
            diff=[(i,o) for i,o in zip(before,after) if i[4]!=o[4]]
            for l,r in zip(before,after):
                assert l[:4]==r[:4]
                routes.append(dict(rep=rep,t=t,request=l[0],arrival_ms=l[1],length=l[2],group=l[3],
                              before=l[4],after=r[4],changed=int(l[4]!=r[4]),
                              before_load=' '.join(map(str,l[5:])),after_load=' '.join(map(str,r[5:]))))
            diffs.append(dict(rep=rep,t=t,changes=len(diff),requests=len(before),
                              prev_e=a['e'],new_e=b['e'],prev_busy=a['busy'],new_busy=b['busy'],
                              first_pair=diff[:1]))
    analysis['routing_examples']=diffs
    if routes:save_csv(dest/'routing_pairs.csv',routes)
    analysis['paper']=paper_metrics(folder,dest)
    analysis['thresholds_ms']=THR
    dump(dest/'evidence.json',analysis)
    return analysis

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',type=Path,default=ROOT)
    p.add_argument('--out',type=Path,default=ROOT/'replay'/'evidence')
    a=p.parse_args()
    print(json.dumps(audit(a.source,a.out),indent=2))
