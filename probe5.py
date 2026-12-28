from concurrent.futures import ProcessPoolExecutor
from argparse import ArgumentParser
from pathlib import Path
from src.probes5 import probe,run
if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('mode',choices=['model','audit','measure','quick','replay'])
    p.add_argument('--out',type=Path,default=Path('study5/probes'))
    p.add_argument('--model',default='models/qwen')
    p.add_argument('--workers',type=int,default=6)
    a=p.parse_args()
    if a.mode in ('model','audit'):probe(a.out,a.model,a.mode=='audit')
    elif a.mode=='quick':
        run(a.out,None,True)
        probe(a.out,None)
    else:
        with ProcessPoolExecutor(a.workers) as pool:run(a.out,pool,a.mode=='replay')
