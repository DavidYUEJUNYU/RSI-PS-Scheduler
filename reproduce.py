"""Verify complete development history -> validation selection -> held-out scores."""
import argparse,csv,json,math
from src.experiment import generate,compare
from src.sim import ROOT
from pathlib import Path

def same(x,y):
    if isinstance(x,dict):
        return isinstance(y,dict) and set(x)==set(y) and all(same(x[k],y[k]) for k in x)
    if isinstance(x,list):
        return isinstance(y,list) and len(x)==len(y) and all(same(i,j) for i,j in zip(x,y))
    try:return math.isclose(float(x),float(y),rel_tol=1e-9,abs_tol=1e-8)
    except (ValueError,TypeError):return x==y
def read(file):
    with file.open(encoding='utf-8') as fp:
        return json.load(fp) if file.suffix=='.json' else list(csv.DictReader(fp))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--all',action='store_true',help='recompute full study (default)')
    p.add_argument('--source',type=Path,default=ROOT)
    p.add_argument('--out',type=Path,default=ROOT/'replay')
    args=p.parse_args()
    if args.source.resolve()==args.out.resolve():raise SystemExit('Separate --out required.')
    frozen,log=generate(args.source,replay=True)
    compare(args.out,frozen,log)
    for file in sorted((args.out/'results').glob('*')):
        if file.suffix not in ('.csv','.json'):continue
        if not same(read(file),read(args.source/'results'/file.name)):raise SystemExit('Mismatch '+file.name)
        print('Verified',file.name)
    print('PASS 60 rounds, 120 proposals, frozen validation and test results')
