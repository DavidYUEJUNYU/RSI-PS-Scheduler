"""Independent arithmetic checks of the report. Uses only Python 3.11 standard library.
Reads the compressed episode archive directly, without importing the experiment code.
"""
import json, gzip, hashlib, math
from collections import Counter
from pathlib import Path
from statistics import mean

D=Path(__file__).resolve().parent
R=(D if (D/'study5').is_dir() else D.parent/'RSI-PS-Scheduler')/'study5'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def eq(x,y):assert math.isclose(x,y,abs_tol=2e-8,rel_tol=5e-10),(x,y)
def ident(p):return hashlib.sha256(json.dumps(p,sort_keys=True,separators=(',',':')).encode()).hexdigest()[:12]
def episodes(path,seed):
    a={}
    programs=read(path/'programs.json')
    for chunk in sorted(path.glob('rows_*.json.gz')):
        part=json.loads(gzip.decompress(chunk.read_bytes()))
        assert not set(a).intersection(part)
        a.update(part)
    assert a.keys()==programs.keys()
    n=len(seed)
    for h,v in a.items():
        assert ident(programs[h])==h
        assert len(v) in (4*n,6*n)
        assert [x['seed'] for x in v]==list(seed)*(len(v)//n)
        assert all(x['n']==y['n'] for x,y in zip(v,a[ident('base')]))
    return a
def score(a,ps,n):
    rows=[a[ident(p)][:n*4] for p in ps]
    return (mean(mean(x['cost'] for x in r) for r in rows),
        sum(max(x['limits'])>1+1.e-10 for r in rows for x in r))
def drop(a,b):return 100*(1-b/a)

def verify_training():
    cnt=Counter()
    for t in ['gpu','cache','direction/source']:
        root=R/t
        supplementary='source' in t
        arms=('direction','ordinary') if supplementary else ('paired','random')
        for r in range(16):
            parent=['value','gain']
            old=None
            for i in range(1,9):
                d=read(root/'rounds'/f'{r:02d}_{i:02d}.json')
                assert d['rep']==r and d['step']==i and d['parent']==parent
                if old:assert old==d['before']
                else:assert len(set(d['before'].values()))==1
                old=d['after']
                for h in old.values():assert (root/'adapters'/(h+'.npz')).exists()
                assert len(d['cells'])==25 and len(d['rows'])==8
                best=min(d['cells'],key=lambda v:(max(v['all']['risk']-1,0),v['all']['cost']))
                f=[d['rows'][axis*4+c-1]['code'] if c else parent[axis] for axis,c in enumerate((best['i'],best['j']))]
                parent=d['feedback']['leader']
                assert f==parent
                counts=[]
                for arm in arms:
                    if supplementary:
                        pairs=d['labels'][arm]['new']
                        q=d['labels'][arm]['replay']
                    else:
                        pairs=d['labels'][arm]
                        q=d['rehearsal']
                    assert all(u//4==v//4 for u,v in pairs)
                    counts.append(([u//4 for u,v in pairs],len(q)))
                    g=d['training'][arm]
                    assert len(g['initial'])==len(pairs)+len(q)==len(g['end'])
                    assert len(g['loss'])==(3 if pairs or q else 0)
                    assert (d['before'][arm]!=old[arm])==bool(pairs or q)
                assert counts[0]==counts[1]
                if not supplementary:
                    cnt.update(new=len(pairs),one=len(set(counts[0][0])),replayed=len(q),rounds=1,
                               shared=len(set(map(tuple,d['labels']['paired'])) & set(map(tuple,pairs))))
            assert old==read((root.parent if supplementary else root)/'endpoints.json')[r]
    assert cnt==dict(new=763,one=413,replayed=798,rounds=256,shared=372),cnt
    print('training',dict(cnt),'supplement rounds 128')
def verify_old():
    for k,v in read(R/'probes'/'matching.json').items():
        if not k.endswith('_1'):continue
        mass={int(n):m for n,m in v['loss']['ways'].items()}
        total=math.prod(math.comb(n,r) for n,r in v['sizes'])
        assert sum(mass.values())==total
        eq(sum(i*n for i,n in mass.items())/total,v['loss']['random'])
        eq(sum(n for i,n in mass.items() if i<=v['loss']['observed'])/total,v['loss']['at_least_as_good'])
        print(k,v['loss']['observed'],round(v['loss']['random'],5),round(v['loss']['at_least_as_good'],6))
def direct(t,extra=False):
    d=(R/'direction' if extra else R)/t
    path=d/('test' if extra else 'direct')
    seeds=(range(5500,5532) if t=='cache' else range(5600,5616)) if extra else range(4700,4716)
    a=episodes(path,seeds)
    table=read(path/'summary.json')
    for arm in table:
        if arm=='base':continue
        for i in range(16):
            y=read(d/'new'/f'{arm}_{i:02d}.json')
            ps=y['policies']
            if arm in ('transfer','transfer_random'):
                src='gpu' if t=='cache' else 'cache'
                assert y['source']==src and y['model']==read(R/src/'endpoints.json')[i]['paired' if arm=='transfer' else 'random']
            if extra and arm in ('ordinary','direction'):
                assert y['model']==read(R/'direction'/'endpoints.json')[i][arm]
            assert len(ps)==(24 if extra else 12)
            cost,_=score(a,ps,len(seeds))
            eq(cost,table[arm]['by_rep'][i])
        eq(mean(table[arm]['by_rep']),table[arm]['cost'])
        eq(drop(score(a,['base'],len(seeds))[0],table[arm]['cost']),table[arm]['saved'])
    print('direction' if extra else 'direct',t,{k:round(drop(table['frozen']['cost'],x['cost']),5) for k,x in table.items()})
def deployment(t):
    path=R/t/'test'
    a=episodes(path,range(4800,4928))
    table=read(path/'summary.json')
    roster=read(path/'roster.json')
    base=score(a,['base'],128)[0]
    for k,rg in roster.items():
        ps=[p[0] for p in rg]
        cost,bad=score(a,ps,128)
        eq(table[k]['cost'],cost)
        eq(table[k]['saved'],drop(base,cost))
        assert table[k]['bad']==bad
    print('deploy',t,{k:(round(table[k]['saved'],5),table[k]['bad']) for k in ('v4','frozen','paired','hand','random')})
    if t=='gpu':
        fail=[x for p in roster['paired'] for x in a[ident(p[0])][:512] if max(x['limits'])>1+1.e-10]
        assert all(x['scene']=='burst' and x['limits'][0]>1 for x in fail)
        assert Counter(x['seed'] for x in fail)=={4913:9,4898:6,4900:1}
        assert table['short']['bad']==355 and table['no_drain']['bad']==16
    else:assert table['debt_only']['bad']==3555 and table['paired']['bad']==0

def restricted(t):
    d=R/'conditional'/t
    seeds=range(5800,5832) if t=='gpu' else range(5900,5932)
    rows=episodes(d/'direct',seeds)
    tab=read(d/'probabilities.json')
    summ=read(d/'summary.json')
    assert len(rows)==401 and len(tab['forms'])==20
    costs=[score(rows,[[x,y]],32)[0] for x in tab['forms'] for y in tab['forms']]
    for k,rr in tab['table'].items():
        for j,r in enumerate(rr):
            x,y=r['distribution']
            eq(sum(x),1)
            eq(sum(y),1)
            q=sum(a*b*costs[i*20+h] for i,a in enumerate(x) for h,b in enumerate(y))
            eq(q,summ[k]['by_rep'][j])
        eq(mean(summ[k]['by_rep']),summ[k]['cost'])
    print('restricted',t,{k:round(v['saved'],4) for k,v in summ.items()})
if __name__=='__main__':
    verify_training()
    verify_old()
    for t in ('gpu','cache'):
        direct(t)
        deployment(t)
        direct(t,True)
        restricted(t)
    print('PASS')
