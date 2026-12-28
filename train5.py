"""Train source adapters, or replay the exact archive without model downloads."""
from concurrent.futures import ProcessPoolExecutor
from argparse import ArgumentParser
from pathlib import Path
from src.train5 import run,Writer5,record
REPS=16
STEPS=8
def main():
    p=ArgumentParser()
    p.add_argument('mode',choices=['train','quick','replay','audit'])
    p.add_argument('--model',default='models/qwen')
    p.add_argument('--out',type=Path,default=Path('study5'))
    p.add_argument('--workers',type=int,default=9)
    p.add_argument('--task',choices=['gpu','cache','both'],default='both')
    a=p.parse_args()
    if a.mode=='train' and (a.out/'release.json').exists():raise ValueError('Use --out fresh_run/v5 to train.')
    net=Writer5(a.model) if a.mode in ('train','audit') else None
    with ProcessPoolExecutor(a.workers) as pool:
        for task in ('gpu','cache') if a.task=='both' else [a.task]:
            runs=[]
            for rep in range(REPS):
                state=run(a.out,net if a.mode=='train' else None,pool,task,rep,STEPS,quick=a.mode in ('quick','audit'))
                runs.append(state)
                if a.mode=='audit':
                    from src.verify5 import audit
                    audit(a.out,task,rep,net)
            record(a.out/task/'endpoints.json',runs,a.mode!='train')
            print('PASS',task,a.mode,len(runs),'repetitions',flush=True)
if __name__=='__main__':main()
