from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from argparse import ArgumentParser
from src.direction5 import train
from src.policy5 import Writer5

if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('mode',choices=['train','generate','test','quick','replay','audit'])
    p.add_argument('--model',default='models/qwen')
    p.add_argument('--out',type=Path,default=Path('study5/direction'))
    p.add_argument('--workers',type=int,default=10)
    a=p.parse_args()
    if a.mode in ('train','generate','test') and (a.out.parent/'release.json').exists():raise ValueError('Use a fresh directory.')
    net=Writer5(a.model) if a.mode in ('train','generate','audit') else None
    with ProcessPoolExecutor(a.workers) as pool:
        if a.mode in ('train','audit','quick','replay'):train(a.out,net,pool if a.mode in ('train','replay') else None,a.mode)
        if a.mode!='train':
            from src.direction5 import diagnose
            diagnose(a.out,net,pool if a.mode in ('test','replay') else None,a.mode)
