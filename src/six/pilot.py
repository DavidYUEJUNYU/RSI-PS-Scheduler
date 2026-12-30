"""Engineering runs. Only on development seeds."""
from .gpu import *
from itertools import product
from concurrent.futures import ThreadPoolExecutor
import time,sys
def pilot(configs,n=128,start=6000,scenes=SCENES,save=None,workers=8):
    T=time.perf_counter()
    assert start>=6000 and start+n<=10000
    work=[(sc,s) for sc in scenes for s in range(start,start+n)]
    policy_run(*work[0])
    with ThreadPoolExecutor(workers) as pool:
        def bg(a):
            b=base6(*a)
            return (b[0],*b[1],len(b[2]))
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
        stream=pool.map(run,product(range(len(configs)),range(0,len(work),24)))
        lines=[]
        for sig,policy,mode,opt in configs:
            r=np.array([x for j in range(0,len(work),24) for x in next(stream)]).reshape(len(scenes),n,-1)
            gain=100*(1-r[:,:,0].mean(1)/refs[:,:,0].mean(1))
            stat=(r[:,:,1:6]-refs[:,:,1:6])/[50,.005,.005,.005,.005]
            fail=np.sum(stat.max(2)>1+1e-9,1)
            risk=np.sum(stat[:,:,1:].max(2)>1+1e-9,1)
            worst=stat.mean(1).max(1)
            eq=100*(1-r[:4,:,0].mean()/refs[:4,:,0].mean())
            mix=100*(1-(r[:4,:,0]*refs[:4,:,6]).sum()/(refs[:4,:,0]*refs[:4,:,6]).sum())
            fmt=lambda a:' '.join(str(x) for x in a)
            line=f'{sig} {eq:.2f} {mix:.2f} | {fmt(gain.round(2))} | {fmt(fail)} | {fmt(risk)} | {fmt(worst.round(2))} | {fmt(r[:,:,6].mean(1).round())} | {fmt(stat[:, :,0].mean(1).round(2))}'
            print(line,flush=True)
            lines.append(line)
        if save:open(save,'w').write('\n'.join(lines))
    print('timing',time.perf_counter()-T,'traces',len(work)*len(configs))
def gp(sig='hand',program=HAND,mode=2,**opts):
    o=PARAM.copy()
    for k,v in opts.items():o[int(k[1:])]=v
    return (sig,program,mode,o)
if __name__=='__main__':
    C=[gp('fifth',mode=1),gp('minD',p6=100.),gp()]
    for credit in [0.,.2,.5,1.]:
        for cap in [6.,10.,13.,16.]:
            C.append(gp(f'M{credit}x{cap}',p12=credit,p13=cap))
    for code in ('gain','gain + value','gain + value - loss','value','gain - cost - risk','room - risk','gain + value - risk - loss','gain - load','gain - cost','gain + value - cost','gain - risk','value - risk','value - risk - loss'):
        C.append(gp(code.replace(' ',''),(code,code)))
    pilot(C)
