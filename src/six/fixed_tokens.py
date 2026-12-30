"""Describe the workload behind the power measurements, without inferring variable-length costs."""
import hashlib
from collections import Counter
import numpy as np
from .io import read,arrays
from .experiment import is_complete

# Qwen2.5-1.5B-Instruct generation_config.json, measured local file
CONFIG_SHA256='e558847a8b4402616f1273797b015104dc266fe4b520056fca88823ba8f8ebe6'
END=(151645,151643)
BASE='base'
SCHEDULES=(BASE,'v5','online_12')

def counts(y,ref):
    """A stop token counts as completed work. Only later positions are past the stop."""
    if y.ndim!=2 or y.shape!=ref.shape or y.shape[0]<1 or y.shape[1]<1:
        raise ValueError('Need two matching nonempty sequences per request')
    n,width=y.shape
    def stop(ids):
        marks=np.isin(ids,END)
        return np.where(np.any(marks,axis=1),np.argmax(marks,axis=1)+1,width+1)
    first=stop(y)
    retained=np.minimum(first,width)
    other=np.minimum(stop(ref),width)
    matched=y==ref
    active=np.arange(width)[None,:]<retained[:,None]
    same_until_stop=(retained==other) & np.all(matched | ~active,axis=1)
    return dict(requests=n,positions=y.size,stopped=int((first<=width).sum()),
                stopped_first=int((first==1).sum()),ended_before_last=int((first<width).sum()),
                after_stop=int((width-retained).sum()),up_to_first_stop=int(retained.sum()),
                exact_all=int(np.all(matched,axis=1).sum()),exact_to_stop=int(same_until_stop.sum()),
                exact_positions=int(matched.sum()),unchanged_neighbors=int((y[:,1:]==y[:,:-1]).sum()),
                neighbors=n*(width-1))

def summarize_outputs(source):
    root=source/'gpu'
    schedule=read(root/'hardware_plan/plan.json.gz')['tasks']
    rows=[]
    for group in schedule:
        loc=root/'hardware'/f"block{group['k']:02}"
        assert is_complete(loc)
        observed=arrays(loc/'output_tokens.npz')
        assert set(observed)==set(SCHEDULES)
        for k in SCHEDULES:
            item=read(loc/(k+'.json.gz'))
            y=observed[k]
            assert y.shape==(group['n'],128)
            assert hashlib.sha256(y.astype('<i4').tobytes()).hexdigest()==item['output_sha256']
            stat=counts(y,observed[BASE])
            assert 0<=stat['exact_all']<=stat['exact_to_stop']<=group['n']
            assert stat['after_stop']+stat['up_to_first_stop']==stat['positions']
            rows.append(dict(block=group['k'],scene=group['scene'],method=k,counts=stat))
    assert len(rows)==len(schedule)*3
    totals={}
    for k in SCHEDULES:
        c=Counter()
        for row in rows:
            if row['method']==k:c.update(row['counts'])
        assert c['requests']==sum(group['n'] for group in schedule)
        assert c['positions']==c['requests']*128
        totals[k]=dict(c)
    assert totals[BASE]['exact_all']==totals[BASE]['requests']
    return dict(stop_ids=list(END),config_sha256=CONFIG_SHA256,baseline=BASE,
                fixed_width=128,totals=totals,windows=rows)
