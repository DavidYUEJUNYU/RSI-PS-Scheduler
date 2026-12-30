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
    p.add_argument('--phase',default='source')
    p.add_argument('--start',type=int,default=0)
    p.add_argument('--end',type=int,default=cfg.REPS)
    p.add_argument('--workers',type=int,default=7)
    a=p.parse_args()
    if not __debug__:raise RuntimeError('Keep Python assertions enabled.')
    if not 0<=a.start<a.end<=cfg.REPS:p.error('repetition range')
    if a.stage=='train':
        from src.six.experiment import train
        return train(a.out,a.model,a.tasks,a.start,a.end,a.arms,a.workers)
    if a.stage in ('audit','replay'):
        from src.six.replay import audit
        return audit(a.source,a.out,a.tasks,a.start,a.end,a.workers,a.stage=='replay',a.arms)
    if a.stage=='draw':
        from src.six.generate import generate
        return generate(a.out,a.model,a.tasks,a.phase,a.start,a.end)
    if a.stage in ('validate','confirm','verify-cal','verify-test'):
        from src.six.evaluation import validate,confirm
        method=validate if a.stage in ('validate','verify-cal') else confirm
        return method(a.source,a.out,a.tasks,a.workers,a.stage.startswith('verify'))
    if a.stage=='few':
        from src.six.few import adapt
        return adapt(a.out,a.model,a.start,a.end,a.workers)
    if a.stage in ('external','verify-external'):
        from src.six.external import run
        return run(a.source,a.out,a.tasks,a.workers,a.stage.startswith('verify'))
    if a.stage in ('predict','verify-predict','odds','verify-odds','rect','verify-rect','teacher','text'):
        from src.six.challenge import challenge_pred,trial,actual_pred,raw_model
        stage=a.stage.replace('verify-','')
        if stage in ('teacher','text'):
            return raw_model(a.out,a.model,a.tasks,a.start,a.end,stage=='text')
        if stage=='rect':return trial(a.source,a.out,a.tasks,a.workers,a.stage.startswith('verify'))
        return (challenge_pred if stage=='predict' else actual_pred)(a.source,a.out,a.tasks,a.stage.startswith('verify'))
    if a.stage in ('diagnose','diagnosis-test','verify-diagnosis'):
        from src.six.diagnostic import diagnostic_sample,assess
        if a.stage=='diagnose':
            return diagnostic_sample(a.source,a.out,a.model,a.tasks,a.start,a.end)
        return assess(a.source,a.out,a.tasks,a.workers,a.stage=='verify-diagnosis')
    if a.stage in ('board-plan','board-smoke','board','verify-board'):
        from src.six.silicon import run,plan,board_data
        if a.stage=='board-plan':return plan(a.source,a.out)
        if a.stage=='verify-board':
            plan(a.source,a.out,True)
            return print('Paired hardware blocks',board_data(a.source).shape)
        return run(a.out,a.model,a.stage=='board-smoke')
    if a.stage in ('ablate','verify-ablate'):
        from src.six.ablate import run
        return run(a.source,a.out,a.tasks,a.workers,a.stage=='verify-ablate')
    if a.stage in ('report','report-core'):
        from src.six.stats import overview
        overview(a.source,a.out,a.tasks,a.stage=='report')
        return
    p.error('unknown stage')
if __name__=='__main__':main()
