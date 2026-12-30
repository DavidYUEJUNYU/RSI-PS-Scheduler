from .cache import *
from ..domains import signature,baseline
from ..safe5 import cache
from concurrent.futures import ThreadPoolExecutor
import time
def verify(seeds):
    count=0
    for sc in SCENES:
        for s in seeds:
            for mode,p in [(0,HAND),(1,HAND),(1,('cost - value * risk','risk + cost + gain'))]:
                z=policy_run(sc,s,p,mode)
                ref=cache(p,sc,s,check=True) if mode else baseline('cache',sc,s)
                assert z[0]==ref[0] and z[1][0]==ref[1][0] and signature(z[2].tolist())==ref[3],(sc,s,p,z[:2],ref,signature(z[2].tolist()))
                count+=1
    print('Cache parity',count)
def pilot(configs,n=192,start=6000,scenes=SCENES,workers=8):
    T=time.perf_counter()
    assert start>=6000 and start+n<=10000
    work=[(sc,s) for sc in scenes for s in range(start,start+n)]
    policy_run(*work[0])
    with ThreadPoolExecutor(workers) as pool:
        def bg(a):
            b=base6(*a)
            return (b[0],*b[1])
        refs=np.array(list(pool.map(bg,work))).reshape(len(scenes),n,-1)
        print('reference',refs[:,:,0].mean(1).round(2),'time',time.perf_counter()-T)
        def run(pair):
            i,sub=pair
            sig,policy,mode,opt=configs[i]
            subwork=work[sub:sub+24]
            z=[]
            for sc,s in subwork:
                e,r,a,_,d=policy_run(sc,s,policy,mode,opt)
                z.append([e,*r,d[0],d[1],d[2],d[3]])
            return z
        stream=pool.map(run,((i,k) for i in range(len(configs)) for k in range(0,len(work),24)))
        for sig,policy,mode,opt in configs:
            r=np.array([x for j in range(0,len(work),24) for x in next(stream)]).reshape(len(scenes),n,-1)
            gain=100*(1-r[:,:,0].mean(1)/refs[:,:,0].mean(1))
            stat=(r[:,:,1]-refs[:,:,1])/.01
            assert stat.max()<=1+1e-9
            eq=100*(1-r[:4,:,0].mean()/refs[:4,:,0].mean())
            fmt=lambda a:' '.join(str(x) for x in a)
            print(f'{eq:.3f} {sig} | {fmt(gain.round(2))} | {fmt(stat.mean(1).round(2))} | {fmt(r[:,:,2:5].mean((0,1)).round())}',flush=True)
    print('timing',time.perf_counter()-T,'traces',len(work)*len(configs))
def cp(sig='hand',program=HAND,mode=2,**opts):
    o=PARAM.copy()
    for k,v in opts.items():o[int(k[1:])]=v
    return (sig,program,mode,o)
if __name__=='__main__':
    verify([6011,6012,6013])
    C=[cp('fifth',mode=1)]
    for expr in ('gain','gain - risk','gain + value - risk','gain + value - past','gain + value - loss','value - loss','value - risk - cost','value - past - cost','value / cost','value / loss','value - risk - loss','gain - loss - risk','gain + value - risk - load','gain - load','gain - past - load','value - load - cost','value - load - loss','gain + value - risk - past','gain - loss','value * gain','gain - cost * risk','gain - past','gain - risk - past','gain - past - risk - loss','value - loss - past','value - risk - loss - cost'):
        for bypass in [0.,1.]:
            for margin in ('1','gain + value - risk'):
                C.append(cp(f'{expr.replace(" ","")}|{int(bypass)}|{margin[0]}',(expr,margin),p0=bypass))
    pilot(C)
