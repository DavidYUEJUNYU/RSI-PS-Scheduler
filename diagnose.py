"""Post-freeze diagnostics. Recount actual fallbacks and probe code equivalence."""
import argparse
import csv
from statistics import mean
from pathlib import Path
from src.experiment import load,save_csv
from src.guard import SPLITS
from src.sim import ROOT,BASE,SCENES,simulate
from src.programs import Estimator,make_router,readrows
from reproduce import same
def diagnostics(src,out):
    m=Estimator(src)
    counts=[]
    original=load(src/'results'/'versions.json')
    repairs=load(src/'repair'/'frozen.json')
    reference={(x['arm'],int(x['rep']),x['load'],int(x['seed'])):x for x in readrows(src/'repair'/'test.csv')}
    for k in ('fresh','repair'):
        for rep,p in enumerate(repairs[k]):
            for sc in SCENES[:4]:
                for seed in SPLITS['confirm']:
                    route=make_router(m,p)
                    z=simulate(BASE,sc,seed,router=route)
                    expected=reference[k,rep,sc,seed]
                    assert abs(z['e']-float(expected['e']))<1e-6 and abs(z['tt']-float(expected['tt']))<1e-6
                    counts.append(dict(arm=k,rep=rep,load=sc,seed=seed,n=z['n'],alarms=route.alarms))
            rows=[q for q in counts if q['rep']==rep and q['arm']==k]
            print(k,rep,'alarms',sum(q['alarms'] for q in rows),sum(q['n'] for q in rows))
    save_csv(out/'alarms.csv',counts)
    if src!=out and not same(readrows(src/'alarms.csv'),readrows(out/'alarms.csv')):
        raise ValueError('alert replay mismatch')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',type=Path,default=ROOT/'evolution')
    p.add_argument('--out',type=Path,default=ROOT/'replay'/'v2')
    a=p.parse_args()
    diagnostics(a.source,a.out)
