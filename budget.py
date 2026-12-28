import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
from concurrent.futures import ProcessPoolExecutor
from argparse import ArgumentParser
from pathlib import Path
from src.ledger import main
if __name__=='__main__':
    ap=ArgumentParser()
    ap.add_argument('mode',choices=['calibrate','confirm','quick','replay'])
    ap.add_argument('--out',type=Path,default=Path('study4'))
    ap.add_argument('--workers',type=int,default=7)
    args=ap.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        for t in ('gpu','cache'):main(args.out,t,args.mode,pool)
