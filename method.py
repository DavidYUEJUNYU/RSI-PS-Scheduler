"""Entry point for the two-task protocol. Archived evidence remains read only."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
from concurrent.futures import ProcessPoolExecutor
import argparse
from pathlib import Path
from src.transfer import train,freeze,REPS

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=['train','replay','inspect','test','verify','quick','model','updates'])
    ap.add_argument('--task',choices=['gpu','cache','both'],default='both')
    ap.add_argument('--out',type=Path,default=Path('study4'))
    ap.add_argument('--model-dir',type=Path)
    ap.add_argument('--workers',type=int,default=6)
    ap.add_argument('--limit',type=int,default=REPS)
    args=ap.parse_args()
    if args.mode in ('train','model','updates') and not args.model_dir:ap.error('--model-dir required')
    if args.mode=='train' and args.out.resolve()==Path('study4').resolve() and (Path('study4')/'release.json').exists():
        ap.error('Train in a new directory using --out fresh_run/study4')
    if args.mode=='quick':
        from src.analysis4 import verify_data
        verify_data(args.out)
        return
    with ProcessPoolExecutor(args.workers) as pool:
        for task in (('gpu','cache') if args.task=='both' else [args.task]):
            if args.mode in ('train','replay'):
                runs=train(args.out,task,pool,args.model_dir if args.mode=='train' else None,args.limit)
                if args.limit==REPS:freeze(args.out,task,pool,runs,save=args.mode=='train')
            elif args.mode in ('model','updates'):
                from src.check4 import verify_model
                verify_model(args.out,task,args.model_dir,args.mode=='updates')
            else:
                from src.analysis4 import audit,test
                if args.mode in ('inspect','verify'):audit(args.out,task,pool,args.mode=='verify')
                if args.mode in ('test','verify'):test(args.out,task,pool,args.mode=='verify')
if __name__=='__main__':main()
