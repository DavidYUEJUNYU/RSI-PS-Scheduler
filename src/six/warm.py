import time,numpy as np
from .writer import *
from .semantic import uniform
def test():
    t=time.perf_counter()
    w=Writer6('../Qwen2.5-1.5B-Instruct')
    print('loaded',time.perf_counter()-t,w.info,flush=True)
    codes=uniform(175,6)
    a=Head()
    for task in ['gpu','cache']:
        w.reset(44)
        t=time.perf_counter()
        q=diagnosis(task,codes[0],[.98,.99,.9,.2,.8,.54],'')
        idea=w.explain(q,991);print(hint(idea),time.perf_counter()-t)
        t=time.perf_counter()
        z=w.generate(task,6,444,None)
        print([r['code'] for r in z],time.perf_counter()-t)
        rows=[(role,z[k+6*role]['code'],z[k+1+6*role]['code']) for k in range(0,6,2) for role in (0,1)]
        a.add(rows,[(z[0]['code'],z[1]['code'],z[6]['code'],z[7]['code'])])
        t=time.perf_counter()
        u=w.update(task,rows)
        print('loss',u['loss'],'time',time.perf_counter()-t)
        t=time.perf_counter()
        y=w.generate(task,6,444,a)
        print([r['code'] for r in y],time.perf_counter()-t)
        y2=w.generate(task,6,444,a)
        assert [r['code'] for r in y]==[r['code'] for r in y2]
        print('repeat OK',w.t.cuda.max_memory_allocated()/2**20,flush=True)
if __name__=='__main__':test()
