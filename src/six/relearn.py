"""Repeat the last protocol without giving the optimizer test scores.

The input is the original end-of-round-ten adapter and the sealed composition
ledger. The only comparison is between archived and freshly regenerated
tensors and draws. Repeats have their own seeds. Wall time and sensors must
not enter an equality test.
"""
import os
if __name__ == '__main__':
    for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[name]='1'
import argparse
from pathlib import Path
import numpy as np
from . import splits as cfg
from .experiment import is_complete
from .io import arrays,read,write,sha
from .rollout import ARMS,GROUPS,STEPS,LOCATION,DRAWS,run


def scientific_fields(obj):
    if isinstance(obj,dict):
        return {k:scientific_fields(v) for k,v in obj.items() if k not in {'utc','elapsed','setup'}}
    if isinstance(obj,list):
        return [scientific_fields(v) for v in obj]
    return obj


def compare(before,after):
    assert before.resolve()!=after.resolve()
    assert is_complete(before) and is_complete(after)
    archived=read(before/'draw.json.gz')
    check=read(after/'draw.json.gz')
    assert set(archived['trained'])==set(GROUPS) and set(archived['arms'])==set(ARMS)
    report={'task':archived['task'],'repeat':archived['repeat'],'updates':0,'pairs':0,'arrays':0,'elements':0}
    for k in GROUPS:
        ref=archived['trained'][k]['plan']
        got=check['trained'][k]['plan']
        assert len(ref)==len(got)==STEPS
        for j,(a,b) in enumerate(zip(ref,got)):
            assert a==b,(before,k,j+1,[key for key in a if a[key]!=b.get(key)])
        report['updates']+=len(got)
        for suffix in ('.npz','_steps.npz'):
            name=k+suffix
            gold=arrays(before/name)
            actual=arrays(after/name)
            assert gold.keys()==actual.keys()
            for key,arr in gold.items():
                assert arr.dtype==actual[key].dtype and np.array_equal(arr,actual[key]),(before,name,key)
                report['arrays']+=1
                report['elements']+=int(arr.size)
    for k in ARMS:
        old=archived['arms'][k]['rows'];new=check['arms'][k]['rows']
        assert old==new and len(new)==2*DRAWS,(before,k)
        report['pairs']+=DRAWS
    assert scientific_fields(archived)==scientific_fields(check),before
    report.update(origin=sha(before/'draw.json.gz'),regenerated=sha(after/'draw.json.gz'))
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',type=Path,required=True)
    p.add_argument('--out',type=Path,default=cfg.ROOT/'replay'/'relearn')
    p.add_argument('--tasks',choices=cfg.TASKS,nargs='+',default=cfg.TASKS)
    p.add_argument('--start',type=int,default=0)
    p.add_argument('--end',type=int,default=cfg.REPS)
    a=p.parse_args()
    if not __debug__ or not 0<=a.start<a.end<=cfg.REPS or len(a.tasks)!=len(set(a.tasks)):
        p.error('Enable assertions and specify non-overlapping tasks and repeats.')
    folder=a.out.resolve()
    if folder==cfg.ROOT or any(d in (folder,*folder.parents) for d in
        [LOCATION,cfg.ROOT/'src',cfg.ROOT/'study5',cfg.ROOT/'data',a.model.resolve()]):
        p.error('Use a separate output directory.')
    for t in a.tasks:
        for r in range(a.start,a.end):
            if not is_complete(cfg.folders(LOCATION/'rollout',t,r)/'proposal'):
                p.error('Original proposal not yet available.')
            if (cfg.folders(folder,t,r)/'proposal'/'complete.json').exists():
                p.error('Use a new output, or --start and --end for a disjoint slice.')
    # run() performs the machine and local model digest preflight before loading.
    run(cfg.ARCHIVE,LOCATION,folder,a.tasks,a.model,begin=a.start,end=a.end)
    checks=[]
    for t in a.tasks:
        for r in range(a.start,a.end):
            checks.append(compare(cfg.folders(LOCATION/'rollout',t,r)/'proposal',
                                  cfg.folders(folder,t,r)/'proposal'))
            print('Exact update and emission equality',t,r,flush=True)
    totals={k:sum(c[k] for c in checks) for k in ('updates','pairs','arrays','elements')}
    write(folder/('exact_'+'_'.join(a.tasks)+f'_{a.start:02}_{a.end:02}.json'),
          dict(first=a.start,exclusive_end=a.end,runs=checks,totals=totals))
    print('PASS independent protocol 17 GPU recomputation',totals)


if __name__=='__main__':main()
