"""No Qwen downloads required. Writes recomputed files only to a separate directory."""
import argparse
from pathlib import Path
from src.credit import generate, Judge, Estimator, REFERENCE, ROOT
from src.credit_eval import history,compare,probes
from reproduce import same,read

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--sources',nargs=2,type=Path,default=[ROOT/'credit',ROOT/'credit_syntax'])
    p.add_argument('--out',type=Path,default=ROOT/'replay'/'credit_results')
    p.add_argument('--collect',action='store_true',help='new results only, requires empty directory')
    p.add_argument('--stage',choices=('test','probe','all'),default='all')
    p.add_argument('--expected',type=Path,default=ROOT/'credit_results')
    a=p.parse_args()
    src=dict(zip(('free','syntax'),a.sources))
    if not all((d/'frozen.json').is_file() for d in src.values()):p.error('freeze both runs first')
    if a.collect and a.out.exists() and any(a.out.iterdir()):p.error('use empty directory')
    if not a.collect and a.expected.resolve()==a.out.resolve():p.error('separate output required')
    if any(a.out.resolve()==d.resolve() for d in src.values()):p.error('cannot write to raw input')
    j=Judge(Estimator(REFERENCE))
    if a.stage!='probe':
        for d in src.values():generate(d,replay=True)
        history(src,a.out)
        compare(src,j,a.out)
    if a.stage!='test':probes(src,j,a.out)
    if not a.collect:
        files={f.name for f in a.out.iterdir() if f.suffix in ('.json','.csv')}
        if a.stage=='all' and files!={f.name for f in a.expected.iterdir() if f.suffix in ('.json','.csv')}:
            raise ValueError('result file list')
        for name in sorted(files):
            if not same(read(a.out/name),read(a.expected/name)):raise ValueError('mismatch '+name)
            print('Verified',name)
    print('PASS',a.stage,flush=True)
