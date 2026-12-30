"""Read-only diagnostics for a discrepancy between two NVML series. No clocks are changed."""
import ctypes as C
from pathlib import Path
import time,sys
import numpy as np
from .meter import Sensor
from .io import utc,write,read
from .experiment import check
# Names, types, field IDs from the NVML C headers, in SI units after scaling.
# https://github.com/NVIDIA/go-nvml/blob/main/pkg/nvml/nvml.h
class V(C.Union):
    _fields_=[('real',C.c_double),('ui',C.c_uint),('ul',C.c_ulong),('ull',C.c_ulonglong),('ll',C.c_longlong)]
class F(C.Structure):
    _fields_=[('fid',C.c_uint),('scope',C.c_uint),('stamp',C.c_longlong),('latency',C.c_longlong),
              ('typ',C.c_int),('ret',C.c_int),('x',V)]
FIELDS=(83,185,186,188,190)
def query(m):
    fs=(F*len(FIELDS))()
    for obj,k in zip(fs,FIELDS):obj.fid=k
    q=m.lib.nvmlDeviceGetFieldValues(m.handle,C.c_int(len(fs)),C.byref(fs))
    if q:raise RuntimeError('NVML fields unavailable')
    vals=[getattr(f.x,V._fields_[f.typ][0])*.001 if not f.ret and f.typ<len(V._fields_) else None for f in fs]
    return vals,[int(f.stamp) for f in fs],[int(f.ret) for f in fs]
def summarize(data):
    x=np.array([a['sample'] for a in data['rows']],dtype=float)
    v=np.array([a['values'] for a in data['rows']],dtype=float)
    dt=x[-1,:2]-x[0,:2]
    summary=dict(perf_seconds=dt[0],wall_seconds=dt[1],counter_W=(x[-1,2]-x[0,2])/dt[0],
                 energy_field_W=(v[-1,0]-v[0,0])/dt[0],
                 power_W=np.trapz(x[:,3],x[:,0])/dt[0],temperature_max=x[:,4].max(),
                 mean_field_W=np.trapz(v[:,1],x[:,0])/dt[0],instant_field_W=np.trapz(v[:,2],x[:,0])/dt[0],
                 max_ceiling_W=v[:,3].max(),highest_limit_W=v[:,4].max())
    return {k:(float(w) if np.isfinite(w) else None) for k,w in summary.items()}
def log(where,tag,seconds=30.):
    where=Path(where)
    check(where,'sensors_'+tag)
    m=Sensor()
    try:
        a,b=time.perf_counter(),time.time()
        d=dict(utc=utc(),id=FIELDS,columns=['perf_sec','wall_sec','counter_J','power_W','temp_C'],rows=[])
        while True:
            item=m.read()
            now=[time.perf_counter()-a,time.time()-b,*item]
            val,ts,status=query(m)
            d['rows'].append(dict(sample=now,values=val,timestamp_us=ts,status=status))
            if now[0]>=seconds:break
            time.sleep(.05)
        d['summary']=summarize(d)
        write(where/'sensors'/(tag+'.json.gz'),d)
        print(tag,d['summary'],flush=True)
    finally:m.close()
if __name__=='__main__':log(sys.argv[1],sys.argv[2],float(sys.argv[3]))

def window_metrics(record):
    """Works from two independently timestamped series, never averages the channels."""
    d=record['power']
    a=np.array(d['data'],dtype=float);b=np.array(d['auxiliary'],dtype=float)
    assert len(a)==len(b) and len(a)>2
    t,w=a[:,0],a[:,2]
    dt=t[-1]-t[0]
    def energy(x,y):return float(np.trapz(y,x))
    def finite(x):return float(x) if x is not None and np.isfinite(x) else None
    assert np.all(np.diff(t)>0) and dt>2
    total=energy(t,w)
    assert abs(total-d['integral_J'])<1.e-6
    aux=finite(energy(b[:,0],b[:,1]))
    minp,maxp=t[0]+1.,t[-1]-1.
    tm=np.r_[minp,t[(t>minp)&(t<maxp)],maxp]
    trimmed=energy(tm,np.interp(tm,t,w))
    delta=d['delta_J']
    counter=finite(delta/dt if delta is not None else None)
    limit=finite(b[:,2].max());tokens=record['tokens']
    scale=1000./tokens
    return dict(seconds=record['elapsed'],sampled_s=dt,samples=len(a),mean_W=total/dt,
                counter_W=counter,limit=limit,above_limit=int(counter>limit) if counter is not None and limit is not None else None,
                counter=finite(delta*scale if delta is not None else None),main=total*scale,
                aux=finite(aux*scale if aux is not None else None),trimmed=trimmed*scale,
                abs_distance=finite(abs(aux/total-1.)*100. if aux is not None else None),
                temp_max=finite(a[:,3].max()),temp_in=finite(a[0,3]),temp_end=finite(a[-1,3]),
                lag=float(np.max(np.diff(t))),period=float(np.median(np.diff(t))),tokens=tokens)

def meter_report(root):
    from .silicon import SCENES,METHODS
    from .splits import REPS
    from .stats import contrast
    path=Path(root)/'gpu'
    plan=read(path/'hardware_plan'/'plan.json.gz')
    rows=[]
    for group in plan['tasks']:
        for rank,tag in enumerate(group['order']):
            d=read(path/'hardware'/f"block{group['k']:02}"/(tag+'.json.gz'))
            row=window_metrics(d)
            row.update(rep=group['rep'],scene=group['scene'],method=tag,position=rank)
            rows.append(row)
    def sample(name):
        return [r[name] for r in rows if r[name] is not None]
    def summarize0(key):
        values=sample(key)
        if not values:return {}
        return dict(n=len(values),mean=float(np.mean(values)),median=float(np.median(values)),max=max(values),min=min(values))
    measures={key:summarize0(key) for key in ['mean_W','counter_W','abs_distance','lag','period','temp_max','temp_in','seconds']}
    measures.update(total=len(rows),mismatch=sum(sample('above_limit')),checked=len(sample('above_limit')),
                    raw_count=sum(sample('samples')),seconds_sum=sum(sample('seconds')))
    for k in ('main','aux','trimmed','counter'):
        labels={}
        for name in METHODS:
            costs=np.full((REPS,len(SCENES)),np.nan)
            for r in rows:
                if r['method']!=name:continue
                costs[r['rep'],SCENES.index(r['scene'])]=r[k]
            labels[name]=costs
        z={}
        for b in ('base','v5'):
            fit,ref=labels['online_12'],labels[b]
            ok=np.all(np.isfinite(fit)&np.isfinite(ref),axis=1)
            z[b]=contrast(fit[ok],ref[ok]) if ok.sum()>1 else None
        measures[k]=z
    measures['windows']=rows
    return measures
