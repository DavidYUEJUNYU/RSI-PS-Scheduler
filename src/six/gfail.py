from .pilot import *
from collections import Counter
o=PARAM.copy()
o[7]=5.;o[6]=6.05;o[8]=11;o[14]=4.5;o[10]=.94;o[13]=11.
def work(pair):
    sc,expr,seed=pair
    b=base6(sc,seed)
    e,r,d,_,k=policy_run(sc,seed,(expr,expr),opt=o)
    delta=r[0]-b[1][0]
    if delta<=50:return None
    t=input_gpu(sc,seed)[0][np.where(b[2]!=d)[0][0]]/1000.
    return (sc,expr,seed,round(t,1),round(b[1][0],1),round(r[0],1),*k[:4])
def gfail():
    policy_run('burst',6001)
    with ThreadPoolExecutor(8) as pool:
        for sc,expr in product(['burst','flash','high'],['gain - cost','gain - past','gain + value','gain - load']):
            x=[v for v in pool.map(work,[(sc,expr,j) for j in range(6000,9000)]) if v is not None]
            print(sc,expr,len(x),Counter(int(v[3]/5) for v in x))
            for v in x[:2]:print(v)
gfail()
