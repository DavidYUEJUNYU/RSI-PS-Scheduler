"""CLI for the sixth study. By default all replays and reruns are written under replay/."""
import os,sys
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[name]='1'
import argparse
from pathlib import Path
from src.six import splits as cfg
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage')
    p.add_argument('--out',type=Path,default=Path('replay/six'))
    p.add_argument('--source',type=Path,default=cfg.ARCHIVE)
    p.add_argument('--model',type=Path,default=Path('../Qwen2.5-1.5B-Instruct'))
    p.add_argument('--tasks',nargs='+',choices=cfg.TASKS,default=['gpu','cache'])
    p.add_argument('--arms',nargs='+',choices=cfg.LIVE+cfg.SHARED)
    p.add_argument('--start',type=int,default=0)
    p.add_argument('--end',type=int,default=cfg.REPS)
    p.add_argument('--workers',type=int,default=7)
    a=p.parse_args()
    if not __debug__:raise RuntimeError('Keep Python assertions enabled.')
    if not 0<=a.start<a.end<=cfg.REPS:p.error('repetition range')
    if a.stage=='train':
        from src.six.experiment import train
        return train(a.out,a.model,a.tasks,a.start,a.end,a.arms,a.workers)
    p.error('unknown stage')
if __name__=='__main__':main()
