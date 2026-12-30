"""Read-only robustness checks for the sealed board observations.

No GPU or language model needed. The main estimator and the blocked
bootstrap are in src.six.stats. This script checks every window in
physical order, without changing the primary grouping or dropping blocks.
"""
from pathlib import Path
from datetime import datetime
from bisect import bisect_right
from statistics import mean,median
from collections import Counter
from math import isclose
import argparse,csv

from src.six import splits as cfg
from src.six.io import read,write,sha
from src.six.experiment import is_complete,check
from src.six.metrology import window_metrics
from src.six.fixed_tokens import summarize_outputs

NEW='online_12'
BASES=('base','v5')
TASKS=('low','mid','high')


def pct(a,b):
    assert b>0
    return 100.*(1.-a/b)


def decomposition(a,b):
    """Exact identity. The two changes do not combine by simple addition."""
    ratio=lambda key:a[key]/b[key]
    e=ratio('main')
    span=ratio('sampled_s')
    power=ratio('mean_W')
    if a['tokens']!=b['tokens'] or not isclose(e,span*power,rel_tol=2e-12):
        raise AssertionError('unequal work or inconsistent power interval')
    return dict(saving=100.*(1.-e),clock_saving=pct(a['seconds'],b['seconds']),
                sensor_saving=100.*(1.-span),power_saving=100.*(1.-power),
                calls_saving=pct(a['calls'],b['calls']),error=abs(e-span*power))


def observations(source):
    root=source/'gpu'
    board=root/'hardware'
    prereg=root/'hardware_plan'
    assert is_complete(prereg)
    name=prereg/'plan.json.gz'
    seal=sha(name)
    starts=[]
    for f in board.glob('check_*.json'):
        ok=read(f)
        assert ok['plan']==seal
        assert sum(x['same'] for x in ok['check']['rows'])==512
        starts.append(datetime.fromisoformat(ok['when']))
    assert starts
    starts.sort()
    last=starts[0]
    rows=[]
    for order,g in enumerate(read(name)['tasks']):
        loc=board/f"block{g['k']:02}"
        assert is_complete(loc)
        methods={}
        assert set(g['order'])=={NEW,*BASES} and len(g['order'])==3
        for pos,method in enumerate(g['order']):
            item=read(loc/(method+'.json.gz'))
            now=datetime.fromisoformat(item['when'])
            assert now>last and item['k']==g['k'] and item['method']==method
            assert item['tokens']==g['n']*128
            last=now
            m=window_metrics(item)
            m.update(utc=item['when'],session=bisect_right(starts,now),position=pos+1,
                     calls=g['tapes'][method]['kernels'])
            methods[method]=m
        a=methods[NEW]
        for ref in BASES:
            b=methods[ref]
            assert a['session']==b['session']
            pair=dict(order=order+1,block=g['k'],rep=g['rep'],scene=g['scene'],session=a['session'],
                      tokens=a['tokens'],comparator=ref,position=a['position'],ref_position=b['position'],
                      began=a['utc'],ref_began=b['utc'],temperature=a['temp_in'],ref_temperature=b['temp_in'],
                      main_J_per_1k=a['main'],ref_J_per_1k=b['main'],
                      time_s=a['seconds'],ref_time_s=b['seconds'],power_W=a['mean_W'],ref_power_W=b['mean_W'],
                      sensor_s=a['sampled_s'],ref_sensor_s=b['sampled_s'],
                      calls=a['calls'],ref_calls=b['calls'],**decomposition(a,b))
            rows.append(pair)
    assert len(rows)==len(TASKS)*cfg.REPS*len(BASES)
    return rows


def summary(rows):
    assert rows
    m=lambda k:mean(x[k] for x in rows)
    return dict(n=len(rows),scenes=dict(Counter(x['scene'] for x in rows)),
                main=pct(m('main_J_per_1k'),m('ref_J_per_1k')),median=median(x['saving'] for x in rows),
                cheaper=sum(1 for x in rows if x['saving']>0),
                faster=sum(1 for x in rows if x['clock_saving']>0),fewer_calls=sum(1 for x in rows if x['calls_saving']>0),
                mean_start_C=m('temperature'),ref_mean_start_C=m('ref_temperature'),
                mean_start_delta_C=m('temperature')-m('ref_temperature'),
                median_clock_saving=median(x['clock_saving'] for x in rows),
                median_sensor_saving=median(x['sensor_saving'] for x in rows),
                median_power_saving=median(x['power_saving'] for x in rows),
                mean_W=m('power_W'),ref_mean_W=m('ref_power_W'),
                faster_and_higher_watts=sum(1 for x in rows if x['clock_saving']>0 and x['power_saving']<0),
                faster_yet_higher_energy=sum(1 for x in rows if x['clock_saving']>0 and x['saving']<0),
                fewer_calls_yet_higher_energy=sum(1 for x in rows if x['calls_saving']>0 and x['saving']<0))


def summarize(rows):
    assert {(x['rep'],x['scene']) for x in rows}=={(i,k) for i in range(cfg.REPS) for k in TASKS}
    assert len(rows)==cfg.REPS*len(TASKS)
    out={'all':summary(rows),'max_error':max(x['error'] for x in rows)}
    for group in ('session','scene','position'):
        out[group]={str(name):summary([x for x in rows if x[group]==name])
                    for name in sorted(set(x[group] for x in rows))}
    out['leave_one_out']=[summary([x for x in rows if x['rep']!=i])['main'] for i in range(cfg.REPS)]
    out['leave_min']=min(out['leave_one_out'])
    out['leave_max']=max(out['leave_one_out'])
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=cfg.ARCHIVE)
    p.add_argument('--out',type=Path,default=cfg.ROOT/'replay'/'meter_sensitivity')
    p.add_argument('--analysis',type=Path,default=cfg.ROOT/'study6'/'analysis')
    p.add_argument('--verify',action='store_true')
    opts=p.parse_args()
    if not __debug__:p.error('Enable assertions.')
    dst=opts.out.resolve()
    if any(q in (dst,*dst.parents) for q in (opts.source.resolve(),cfg.ROOT/'src',cfg.ROOT/'data')):
        p.error('Use a separate output directory.')
    if opts.verify and dst==opts.analysis.resolve():p.error('Use a separate replay output.')
    check(dst,'paired_telemetry_sensitivity')
    records=observations(opts.source)
    main_ref=read(opts.analysis/'results.json')['gpu']['hardware'][NEW]
    result={}
    for b in BASES:
        z=summarize([x for x in records if x['comparator']==b])
        assert isclose(z['all']['main'],main_ref['energy_'+b]['effect'],rel_tol=1.e-9,abs_tol=1.e-9)
        result[b]=z
        print('Reference',b,'estimate',round(z['all']['main'],4),'leave-one-out',
              round(z['leave_min'],4),round(z['leave_max'],4),'percent',flush=True)
    if opts.verify:
        from src.six.replay import identical
        identical(result,read(opts.analysis/'sensitivity.json'))
    lengths=summarize_outputs(opts.source)
    if opts.verify:identical(lengths,read(opts.analysis/'fixed_tokens.json'))
    write(dst/'fixed_tokens.json',lengths)
    print('Fixed output positions',lengths['totals'][NEW]['positions'],'past first EOS',lengths['totals'][NEW]['after_stop'])
    write(dst/'sensitivity.json',result)
    with (dst/'paired_windows.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)


if __name__=='__main__':main()
