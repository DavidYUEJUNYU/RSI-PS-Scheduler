"""Standalone recovery study on new seeds. No downloads or API calls."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from argparse import ArgumentParser
from src.congestion import build,confirm,ROOT
from reproduce import same,read

if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('action',choices=['fit','confirm','replay'],default='replay',nargs='?')
    p.add_argument('--out',type=Path,default=ROOT/'replay'/'recovery')
    p.add_argument('--expected',type=Path,default=ROOT/'recovery')
    p.add_argument('--workers',type=int,default=4)
    a=p.parse_args()
    if a.action=='replay' and a.expected.resolve()==a.out.resolve():p.error('separate folder')
    if a.action=='fit' and (a.out/'frozen.json').exists():p.error('empty folder required')
    if a.action=='confirm' and (a.out/'summary.json').exists():p.error('already confirmed')
    with ProcessPoolExecutor(a.workers) as pool:
        if a.action!='confirm':build(pool,a.out)
        if a.action!='fit':confirm(pool,a.out,a.out)
    if a.action=='replay':
        for name in ('frozen.json','training.csv','summary.json','cases.json','test.csv'):
            if not same(read(a.out/name),read(a.expected/name)):raise ValueError('mismatch '+name)
            print('Verified',name)
    print('PASS',a.action)
