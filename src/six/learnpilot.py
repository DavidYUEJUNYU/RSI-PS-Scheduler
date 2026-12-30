from .training import *
from contextlib import ExitStack
import sys
TOP=Path('../sixth/')
if __name__=='__main__':
    job=sys.argv[1]
    root=TOP/job
    amp=float(sys.argv[2]);scale=float(sys.argv[3]);lr=float(sys.argv[4]);nr=int(sys.argv[5]);width=int(sys.argv[6]);rep=int(sys.argv[7])
    w=load_writer('../Qwen2.5-1.5B-Instruct')
    for task in ('gpu','cache'):
        with ExitStack() as st:
            panels=[st.enter_context(Panel(task,range(s,s+8))) for s in (9632,9650)]
            trial=st.enter_context(Panel(task,range(9690,9706)))
            for r in range(rep):
                seed=72221+r
                def check(j,w,h,parent):
                    if j not in (0,nr//2,nr):return
                    for a,b in ([(amp,scale),(0.,0.),(amp,0.),(0.,scale),(amp*.55,scale*.5),(amp*2.,scale)] if j==nr else [(amp,scale)]):
                        rows=w.generate(task,24,302774+r,h,note='',amp=a,scale=b)
                        p=list(zip([r['code'] for r in rows[:24]],[r['code'] for r in rows[24:]]))
                        raw,_=trial.run(p+[parent])
                        v=trial.summarize(raw)
                        print('EVALUATE',task,j,a,b,'direct',np.round(100*(1-v[:-1,0].mean()),2),
                              'first12',np.round(100*(1-v[:12,0].min()),2),'best',np.round(100*(1-v[:-1,0].min()),2),
                              'parent',np.round(100*(1-v[-1,0]),2),'different',len(set(p)),flush=True)
                        write(root/task/str(r)/('dev'+str(j)+'-'+str(a)+'-'+str(b)+'.json.gz'),dict(codes=p+[parent],metrics=v.tolist()))
                with telemetry(root/task/str(r)/'board.json'):
                    live(w,root/task/str(r),task,panels,seed,amp=amp,scale=scale,lr=lr,n=width,rounds=nr,checks=check)
