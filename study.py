"""Version 2. See PROTOCOL.md. All paths are local."""
from pathlib import Path
import argparse
from src.sim import ROOT
from src.revision import search
from src.experiment import load

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=['generate','evaluate','replay'])
    ap.add_argument('--source',type=Path,default=ROOT/'evolution')
    ap.add_argument('--model-dir',type=Path)
    ap.add_argument('--out',type=Path,default=ROOT/'replay'/'v2')
    ap.add_argument('--resume',action='store_true')
    args=ap.parse_args()
    src=args.source.resolve()
    if args.mode=='generate':
        if not args.model_dir or not args.model_dir.is_dir():ap.error('use --model-dir')
        if (src/'frozen.json').exists():ap.error('frozen run, use another --source')
        if (src/'rounds').exists() and not args.resume:ap.error('use empty target or --resume')
        search(src,args.model_dir)
    else:
        from src.benchmark import benchmark
        if not (src/'frozen.json').is_file():ap.error('missing frozen versions')
        if args.mode=='replay':
            if args.out.resolve()==src or src in args.out.resolve().parents:ap.error('separate --out required')
            frozen,records=search(src,replay=True)
            benchmark(src,args.out.resolve(),frozen,records,True)
        else:
            records=[load(p) for p in sorted((src/'rounds').glob('*.json'))]
            benchmark(src,src,load(src/'frozen.json'),records,False)
