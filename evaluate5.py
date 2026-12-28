"""Seal the draws, calibrate independently, then evaluate the frozen decisions."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from src.study5 import DOMAINS,catalog,results,corrected
from src.policy5 import Writer5
def main():
    p=ArgumentParser()
    p.add_argument('mode',choices=['generate','audit','calibrate','confirm','quick','replay'])
    p.add_argument('--out',type=Path,default=Path('study5'))
    p.add_argument('--workers',type=int,default=9)
    p.add_argument('--model',default='models/qwen')
    a=p.parse_args()
    verify=a.mode in ('quick','audit','replay')
    if not verify and (a.out/'release.json').exists():raise ValueError('Select a fresh output directory.')
    gpu=Writer5(a.model) if a.mode in ('generate','audit') else None
    groups={task:catalog(a.out,gpu,task,verify or not gpu) for task in DOMAINS}
    if gpu:return
    modes={'calibrate':['calibrate'],'confirm':['direct','test']}.get(a.mode,['calibrate','direct','test'])
    if a.mode=='confirm' and not all((a.out/t/'calibrate'/'decision.json').exists() for t in DOMAINS):
        raise ValueError('freeze both decisions first')
    with ProcessPoolExecutor(a.workers) as pool:
        for mode in modes:
            for task in DOMAINS:
                results(a.out,groups[task],task,mode,None if a.mode=='quick' else pool,verify)
            if mode=='direct':corrected(a.out,verify)
    print('PASS',a.mode,flush=True)
if __name__=='__main__':main()
