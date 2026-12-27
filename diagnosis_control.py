"""One-round paired interventions. No access to a validation or test outcome."""
from argparse import ArgumentParser
from pathlib import Path
from collections import Counter
from src.credit import (ROOT, ARMS, REPS, STEPS, TYPES, OnlineWriter, checked_adapter,
                        queries, load, dump, save_csv, assert_same, check_codes, idof,
                        Judge, Estimator, REFERENCE, grid, quality, preference, interventions)
from src.grammar import GrammarWriter
from src.credit_eval import changes

DATA=ROOT/'diagnosis'
CONDITIONS={'free':ROOT/'credit','syntax':ROOT/'credit_syntax'}

def records(folder):
    for arm in ARMS:
        for r in range(REPS):
            for t in range(1,STEPS+1):
                key=f'{arm}_{r}_{t}.json'
                donor=f'{arm}_{(r+1)%REPS}_{t}.json'
                row=load(folder/'rounds'/key)
                other=load(folder/'rounds'/donor)
                q=queries(row['query'],other['diagnosis']['raw'])
                yield key,row,dict(donor=donor,model=row['before'],seed=row['seed']+1,queries=q,
                                   identical_state=row['query']==other['query'],
                                   identical_text=row['diagnosis']['raw'].strip()==other['diagnosis']['raw'].strip(),
                                   token_delta=len(other['diagnosis']['tokens'])-len(row['diagnosis']['tokens']))

def generate(mode,path):
    folder=CONDITIONS[mode]
    writer=(GrammarWriter if mode=='syntax' else OnlineWriter)(path)
    for key,row,info in records(folder):
        writer.restore(checked_adapter(folder,info['model']))
        batch=writer.code(info['queries'],info['seed'])
        check_codes(batch)
        file=DATA/mode/key
        result=dict(**info,batch=batch)
        if file.exists():assert_same(result,load(file),file)
        else:dump(file,result)
        print(mode,key,changes(batch,row['batch']),flush=True)

def evaluate(save=False):
    j=Judge(Estimator(REFERENCE))
    details=[];summary={};support=[]
    for mode,folder in CONDITIONS.items():
        off={x['record']:x for x in load(folder/'audit.json')['ablation']}
        for key,r,info in records(folder):
            altered=load(DATA/mode/key)
            assert_same(info,{k:altered[k] for k in info},key)
            checked_adapter(folder,info['model'])
            original=r['batch']
            check_codes(original)
            parsed,mx,policy,win=grid(j,r['parent'],original)
            assert_same(policy,r['leader'],key)
            assert_same(list(mx.values()),r['matrix'],key)
            assert_same(list(win),r['winning_cell'],key)
            pairs=interventions(mx)
            assert_same(preference(r['arm'],mx,pairs),r['preference'],key)
            for ex in r['preference']:
                k=ex['kind'];axis=TYPES.index(k);ids={ex['positive'],ex['negative']}
                comp=next(x for x in pairs if x['kind']==k and {x['left'],x['right']}==ids)
                active=[a for a,b in zip(comp['partners'],comp['signs']) if b]
                opposite=TYPES[1-axis]
                distinct={parsed[opposite][i]['line'] for i in active}
                support.append(dict(mode=mode,round=key,arm=r['arm'],kind=k,reason=comp['reason'],
                                    support=len(active),different_partners=len(distinct)))
            other={'swap':altered['batch']}
            if key in off:other['off']=off[key]['off']
            for treatment,new in other.items():
                n=changes(new,original)
                if treatment=='swap' and info['identical_text']:assert_same(original,new,key)
                p2,m2,pol2,w2=grid(j,r['parent'],new)
                q1=quality(mx[win]);q2=quality(m2[w2])
                pref2=preference(r['arm'],m2,interventions(m2))
                def training_text(examples,batch):
                    return [(ex['kind'],batch[ex['kind']][ex['positive']-1]['raw'],
                             batch[ex['kind']][ex['negative']-1]['raw']) for ex in examples]
                def valid(data):
                    return sum('line' in x for k in TYPES for x in data[k][1:])
                extra=sum(a>0 and original[k][a-1]['raw']!=new[k][a-1]['raw']
                          for a,k in zip(win,TYPES))
                result=dict(mode=mode,arm=r['arm'],record=key,condition=treatment,
                    donor=info['donor'] if treatment=='swap' else '',
                    different_query=(treatment=='swap' and not info['identical_state']),
                    token_delta=info['token_delta'] if treatment=='swap' else 0,
                    changed=n,selected_changed=extra,original_valid=valid(parsed),control_valid=valid(p2),
                    original=idof(policy),control=idof(pol2),winner_diff=policy!=pol2,
                    preference_diff=training_text(r['preference'],original)!=training_text(pref2,new),
                    original_cell=list(win),control_cell=list(w2),
                    original_metrics=mx[win],control_metrics=m2[w2],control_grid=list(m2.values()),
                    outcome='tie' if q1==q2 else 'original' if q1<q2 else 'control')
                details.append(result)
                prefix=treatment+'_'+mode+'_'+r['arm']
                c=summary.setdefault(prefix,Counter())
                c.update(rounds=1,changed=n,selected=extra,valid=valid(parsed),control_valid=valid(p2),
                         winners=int(policy!=pol2),prefs=int(result['preference_diff']))
                c[result['outcome']]+=1
            print(mode,key,flush=True)
    data=dict(summary={k:dict(v) for k,v in summary.items()},details=details,support=support)
    out=DATA/'results.json'
    if save and not out.exists():dump(out,data)
    else:assert_same(data,load(out),out)
    print('PASS',len(details),'one-step comparisons and',len(support),'preference checks')

if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--model-dir',type=Path)
    p.add_argument('--generate',choices=CONDITIONS)
    p.add_argument('--collect',action='store_true')
    a=p.parse_args()
    if a.generate:
        if not a.model_dir:p.error('Provide local weights')
        generate(a.generate,a.model_dir)
    else:evaluate(a.collect)
