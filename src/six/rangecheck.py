from .semantic import uniform
from .bench import Panel
import numpy as np
from .io import write
for task in ('gpu','cache'):
    with Panel(task,range(9510,9526),workers=4,limit=0) as p:
        arr=[];samples=uniform(37371,2400)
        for i in range(0,len(samples),100):
            z,_=p.run(samples[i:i+100])
            arr.extend(p.summarize(z).tolist())
        vals=sorted(zip(arr,samples),key=lambda x:x[0][0])
        print(task,'decile, mean best of 12',np.percentile(100*(1-np.array(arr)[:,0]),[1,10,50,90,99]),100*(1-np.array(arr)[:,0].reshape(-1,12).min(1).mean()))
        for u,v in vals[:4]:print(u[0],v)
        write('../sixth/range-'+task+'.json.gz',vals)
