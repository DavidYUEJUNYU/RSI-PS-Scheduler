"""Read-only machine checks. No cloud APIs, no environment variables or device serial numbers."""
from pathlib import Path
import argparse,platform,os,ctypes,shutil,sys,json,hashlib,time
from datetime import datetime,timezone
def free_mem():
    if os.name=='nt':
        fields=['length','load','total','available','pf','af','tv','av','ev']
        class Stat(ctypes.Structure):
            _fields_=[(name,ctypes.c_uint32 if k<2 else ctypes.c_uint64) for k,name in enumerate(fields)]
        m=Stat();m.length=ctypes.sizeof(m)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
            return dict(total_mib=m.total//2**20,free_mib=m.available//2**20)
    return {}
def main():
    p=argparse.ArgumentParser()
    p.add_argument('stage')
    p.add_argument('--model',type=Path)
    p.add_argument('--check-weights',action='store_true')
    args=p.parse_args()
    import numpy
    info=dict(stage=args.stage,utc=datetime.now(timezone.utc).isoformat(),python=platform.python_version(),host=platform.system(),
        cpu_count=os.cpu_count(),memory=free_mem(),disk_free_mib=shutil.disk_usage('.').free//2**20,numpy=numpy.__version__)
    try:
        import numba
        info.update(numba=numba.__version__)
    except ImportError:pass
    if args.model:
        import torch,transformers
        path=args.model/'model.safetensors'
        assert path.exists() and (args.model/'tokenizer.json').exists()
        info.update(gpu=torch.cuda.get_device_name(0),vram_free_total_mib=[v//2**20 for v in torch.cuda.mem_get_info()],
            torch=str(torch.__version__),transformers=transformers.__version__,model_bytes=path.stat().st_size)
        if args.check_weights:
            h=hashlib.sha256()
            with open(path,'rb') as f:
                for data in iter(lambda:f.read(4*1024*1024),b''): h.update(data)
            info['sha256']=h.hexdigest()
            assert info['sha256']=='dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee'
    print(json.dumps(info,ensure_ascii=False))
if __name__=='__main__':main()
