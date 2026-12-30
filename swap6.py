"""Check the compositional failure on individual observed choices. Standard library only.
This program consumes no model, no simulator and no scores from held-out inputs.
Indices, including option numbers, are zero-based, and local to the respective choice.
"""
import argparse
import json
from audit6 import ROOT, j, data, hashcheck
from functools import lru_cache

TASKS = ('gpu', 'cache', 'pack')
FIELDS = ('gain','value','cost','risk','room','load','past','loss')


def arithmetic(code, rows):
    """A second evaluator specialized to the recorded grammar. No eval or exec."""
    a, op, b, iff, c, cmp, d, other, e, op2, f = code.split()
    assert (iff, cmp, other)==('if', '>', 'else')
    assert op in ('+', '-', '*', '/') and op2 in ('+', '-', '*', '/')
    i, k, l, m, u, v = map(FIELDS.index, [a,b,c,d,e,f])
    assert i!=k and l!=m and u!=v
    for row in rows:
        if row[l]>row[m]: x, y, h = row[i], row[k], op
        else: x, y, h = row[u], row[v], op2
        if h=='+': val=x+y
        elif h=='-': val=x-y
        elif h=='*': val=x*y
        else: val=x/y if abs(y)>=.00001 else 0.
        yield min(1e6,max(-1e6,val))


def experiment(task, rep):
    folder=ROOT/'composition'/task/('r%02d'%rep)/'proposal'
    hashcheck(folder/'complete.json')
    q=j(folder/'draw.json.gz')
    assert q['task']==task and q['repeat']==rep
    raw=folder/'probes.npz'
    values,(n,cols)=data(raw,'values')
    assert cols==len(FIELDS)
    values=[tuple(values[i:i+cols]) for i in range(0,len(values),cols)]
    baseline,_=data(raw,'default')
    expected,_=data(raw,'winner')
    cuts,_=data(raw,'cuts')
    origin,_=data(raw,'origin')
    total=len(expected)
    assert total==q['n'] and n==len(baseline)==cuts[-1] and cuts[0]==0
    choices=[range(a,b) for a,b in zip(cuts,cuts[1:])]
    assert len(choices)==total and all(sum(baseline[i] for i in vs)==1 for vs in choices)
    assert all(-1.e6<=v<=1.e6 for row in values for v in row)
    @lru_cache(maxsize=400)
    def evaluate(code):return tuple(arithmetic(code,values))
    def decision(code):
        scores=evaluate(code[0])
        gate=evaluate(code[1])
        def select(vs):
            # Default is always admitted. Earlier recorded order wins exact ties.
            best=-1; maximum=float('-inf')
            for i in vs:
                if (baseline[i] or gate[i]>0.) and scores[i]>maximum:
                    best=i;maximum=scores[i]
            assert best>=0
            return best
        return [select(vs) for vs in choices]
    def pair(mode,d):
        rows=q['arms'][mode]['rows']
        assert len(rows)==128
        return (rows[d]['code'],rows[d+64]['code'])
    old=tuple(q['anchor'])
    assert list(expected)==decision(old)
    failures=[]
    for d in range(64):
        sep=pair('independent',d)
        both=pair('joint',d)
        assert sep[0]==both[0]
        codes=dict(original=old,rank_only=(sep[0],old[1]),gate_only=(old[0],sep[1]),
                   independent=sep,joint=both)
        results={k:decision(v) for k,v in codes.items()}
        for k in ('rank_only','gate_only','joint'):
            assert results[k]==list(expected)
        misses=[i for i,target in enumerate(expected) if results['independent'][i]!=target]
        assert q['arms']['independent']['miss'][d]==len(misses)
        assert q['arms']['joint']['miss'][d]==0
        if not misses:continue
        i=misses[0]
        rows=choices[i]
        details=[]
        for a in rows:
            details.append(dict(option=a-rows.start,default=bool(baseline[a]),values=dict(zip(FIELDS,values[a])),
                                old_rank=evaluate(old[0])[a],new_rank=evaluate(sep[0])[a],
                                old_gate=evaluate(old[1])[a],independent_gate=evaluate(sep[1])[a],
                                joint_gate=evaluate(both[1])[a]))
        failures.append(dict(rep=rep,draw=d,misses=len(misses),task=task,first_index=i,
             origin=list(origin[4*i:4*i+4]),programs=codes,options=details,
             selected={k:vals[i]-rows.start for k,vals in results.items()}))
    return total,failures


def main():
    if not __debug__:raise RuntimeError('Assertions required')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task',nargs='+',choices=TASKS,default=TASKS)
    p.add_argument('--repeat',type=int,choices=range(16))
    p.add_argument('--draw',type=int,choices=range(64))
    p.add_argument('--summary',action='store_true',help='omit the first mismatching example')
    a=p.parse_args()
    totals=j(ROOT/'composition'/'results.json')
    for t in a.task:
        count=0;cases=[]
        for r in range(16) if a.repeat is None else (a.repeat,):
            n,rows=experiment(t,r)
            count+=n
            cases.extend(rows)
        total=sum(r['misses'] for r in cases)
        if a.repeat is None:
            recorded=totals[t]['metrics']['independent']
            assert len(cases)==recorded['changed'] and total==recorded['miss']
            assert count==totals[t]['decisions'] and totals[t]['metrics']['joint']['miss']==0
        print(f'{t}: {count*64} comparisons. Rank alone 0, gate alone 0, independent {total} losses in {len(cases)} pairs, joint 0.')
        found=next((r for r in cases if a.draw is None or r['draw']==a.draw),None)
        if not a.summary and found:print(json.dumps(found,indent=2))
        if not a.summary and not found:print('No independent failure in the selected rows.')
if __name__=='__main__':main()
