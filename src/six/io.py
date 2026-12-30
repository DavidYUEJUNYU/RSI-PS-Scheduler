"""Portable records, deterministic JSON compression, integrity checks and optional GPU telemetry."""
from pathlib import Path
from contextlib import contextmanager
import numpy as np
import json,gzip,hashlib,time,os,threading,subprocess
from datetime import datetime,timezone
def utc():return datetime.now(timezone.utc).isoformat()
def write(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    data=json.dumps(obj,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()
    tmp=p.with_suffix(p.suffix+'.tmp')
    if p.suffix=='.gz':data=gzip.compress(data,compresslevel=6,mtime=0)
    tmp.write_bytes(data)
    tmp.replace(p)

def read(p):
    p=Path(p);b=p.read_bytes()
    return json.loads(gzip.decompress(b) if p.suffix=='.gz' else b)
def dump(p,**kw):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.tmp')
    with tmp.open('wb') as f:np.savez_compressed(f,**kw)
    tmp.replace(p)
def arrays(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in z.files}
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def manifest(d,paths=None):
    d=Path(d)
    return {p.relative_to(d).as_posix():sha(p) for p in sorted(paths or d.rglob('*')) if p.is_file() and p.name!='seal.json' and p.suffix!='.tmp'}

@contextmanager
def telemetry(path,interval=1.):
    """Read only the local board sensors. Not a wall socket or per-process energy meter."""
    start=utc();t=time.perf_counter()
    readings=[]
    done=threading.Event()
    def sample():
        while not done.is_set():
            try:
                x=subprocess.check_output(['nvidia-smi','--query-gpu=power.draw,temperature.gpu,utilization.gpu,memory.used','--format=csv,noheader,nounits'],
                    creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),stderr=subprocess.DEVNULL,timeout=8).decode()
                readings.append([round(time.perf_counter()-t,4),*list(map(float,x.splitlines()[0].split(',')))])
            except Exception:pass
            done.wait(interval)
    worker=threading.Thread(target=sample,daemon=True);worker.start()
    try:yield
    finally:
        elapsed=time.perf_counter()-t;done.set();worker.join()
        joules=None
        if readings:
            x=np.array(readings)
            joules=float(np.trapz(np.r_[x[0,1],x[:,1],x[-1,1]],np.r_[0,x[:,0],max(x[-1,0],elapsed)]))
        write(path,dict(utc=start,elapsed=elapsed,columns=['s','board_W','temperature_C','gpu_percent','memory_MiB'],samples=readings,estimated_J=joules))
