"""Entry point. Offline data never depend on Torch."""
import argparse,sys
from pathlib import Path
from src.experiment import generate,compare,evaluate,trajectory
from src.sim import ROOT,BASE,FIXED,simulate

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--mode',choices=['smoke','rsi','random'],default='smoke')
    parser.add_argument('--model-dir',type=Path)
    parser.add_argument('--out',type=Path,default=ROOT/'fresh_run')
    args=parser.parse_args()
    if args.mode=='smoke':
        for strategy in (BASE,FIXED):
            m=simulate(strategy,'mid',1,seconds=6)
            print(strategy,'completed',m['completed'],'J/1k',round(m['e'],2),'p95',m['tt'])
        print('PASS')
    else:
        if (args.out/'logs').exists() and any((args.out/'logs').iterdir()):sys.exit('Choose a fresh --out directory.')
        if args.mode=='rsi':
            if args.model_dir is None:parser.error('Pass --model-dir for local inference.')
            frozen,records=generate(args.out,args.model_dir)
            compare(args.out,frozen,records)
        else:
            trajectory('random',0,args.out)
