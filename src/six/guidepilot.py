"""Inference-only comparison of prefix guidance on completed development loops."""
from .training import *
from .bench import utility
from .semantic import uniform
import sys
TOP=Path('../sixth')
def check(w,trial,folder,seed,scales):
    z=read(folder/'history.json.gz')
    task=z['task']
    raw=arrays(folder/('step%02d.npz'%z['rounds']))
    w.restore({k:raw[k] for k in w.adapt})
    h=Head(sample(task,[s[0] for s in z['panels']]))
    for row in z['history']:
        h.add(row['train'],row['flip'],row['grid'],utility(row['stats']))
    for a,b in scales:
        rows=w.generate(task,32,seed,h,note='',amp=a,scale=b)
        p=list(zip([r['code'] for r in rows[:32]],[r['code'] for r in rows[32:]]))
        v=trial.summarize(trial.run(p)[0])
        print(task,folder.parents[1].name,folder.name,a,b,'direct',np.round(100*(1-v[:,0].mean()),2),
              'first12',np.round(100*(1-v[:12,0].min()),2),'best',np.round(100*(1-v[:,0].min()),2),
              'different',len(set(p)),flush=True)
if __name__=='__main__':
    w=load_writer('../Qwen2.5-1.5B-Instruct')
    scales=[(0.,0.),(14.,0.),(14.,12.),(24.,12.),(40.,12.),(60.,18.)]
    for t in ['gpu','cache']:
        with Panel(t,range(9707,9720)) as trial:
            for job in sys.argv[1:]:
                for j in range(2):
                    check(w,trial,TOP/job/t/str(j),701879+j,scales)
