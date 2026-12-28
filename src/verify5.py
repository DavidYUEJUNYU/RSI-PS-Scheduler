"""GPU validation from archived parents; no CPU simulation shortcut used to infer weights."""
import numpy as np
from .learner import fingerprint
from .credit import checked_adapter
from .train5 import history,N
from .experiment import load
from .policy5 import prompts
def compare_generation(a,b):
    assert len(a)==len(b)
    for x,y in zip(a,b):
        assert x['ids']==y['ids'] and x['code']==y['code'] and x['role']==y['role']
        for i,j in zip(x['p'],y['p']):np.testing.assert_allclose(i,j,rtol=.0002,atol=.00002)
def audit(out,task,rep,net):
    from train5 import STEPS
    base=out/task
    assert net.info==load(out/'model.json')
    net.reset(770000+rep)
    book=[]
    for t in range(1,STEPS+1):
        z=load(base/'rounds'/f'{rep:02d}_{t:02d}.json')
        if t==1:assert fingerprint(net.snapshot())==z['before']['paired']==z['before']['random']
        net.restore(checked_adapter(base,z['before']['paired']))
        q=prompts(task)
        compare_generation(net.generate(q,N,z['seed'],True),z['rows'])
        mat={(v['i'],v['j']):v for v in z['cells']}
        examples,merged,prior=history(z['rows'],z['labels'],mat,book,N,t)
        assert prior==z['rehearsal']
        for k,ex in merged.items():
            w=checked_adapter(base,z['before'][k])
            net.restore(w)
            stats=net.update(q,examples,ex)
            predicted=net.snapshot()
            target=checked_adapter(base,z['after'][k])
            def change(x):return np.concatenate([(x[key]-w[key]).ravel() for key in sorted(w)]).astype('float64')
            a,b=change(predicted),change(target)
            d=float(np.linalg.norm(a-b)/max(1e-12,np.linalg.norm(b)))
            cosine=float(a@b/max(np.linalg.norm(a)*np.linalg.norm(b),1e-20)) if ex else 1.
            error=max([0.]+[float(np.max(np.abs(np.asarray(v)-z['training'][k][m]))) for m,v in stats.items() if v])
            print('AUDIT',task,rep,t,k,len(ex),int(fingerprint(predicted)==z['after'][k]),d,cosine,error,flush=True)
            if d>.08 or cosine<.997 or error>.03:raise ArithmeticError('transition outside tolerance')
        net.restore(checked_adapter(base,z['after']['paired']))
