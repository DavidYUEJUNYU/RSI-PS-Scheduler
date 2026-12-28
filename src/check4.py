"""Optional GPU replay of the complete sample stream or a transition audit only."""
import numpy as np
from .transfer import ROUNDS, REPS, ARMS, paths, compare_records, coding
from .domains import NAMES_BY_TASK
from .grammar import GrammarWriter
from .experiment import load
from .credit import checked_adapter,make_examples
from .learner import fingerprint, TYPES

def verify_model(out,task,model_dir,transitions_only=False):
    writer=GrammarWriter(model_dir,NAMES_BY_TASK[task])
    assert writer.info['revision']==load(out/task/'model.json')['revision']
    for rep in range(REPS):
        for arm in ARMS:
            writer.reset(160000+rep)
            for t in range(1,ROUNDS+1):
                f=paths(out,task,arm,rep,t)
                z=load(f); pre=writer.snapshot()
                if fingerprint(pre)!=z['before']:raise ValueError(f)
                if not transitions_only:
                    diag=writer.batch([(z['query'],'Diagnosis:')],42,z['seed'])[0]
                    compare_records(z['diagnosis'],diag,f)
                    qs=coding(task,z['query'],diag['raw'])
                    compare_records(z['queries'],qs,f)
                    batch=writer.code(qs,z['seed']+1)
                    compare_records(z['batch'],batch,f)
                for o in [z['diagnosis']]+[v for k in TYPES for v in z['batch'][k]]:
                    assert writer.token.decode(o['tokens'],skip_special_tokens=True)==o['raw']
                examples=make_examples(z['preference'],z['queries'],z['batch'])
                stat=writer.learn(examples)
                actual=writer.snapshot()
                target=checked_adapter(out/task,z['after'])
                err=max([0.]+[float(np.max(np.abs(np.asarray(data)-z['training'][k]))) for k,data in stat.items() if data])
                def diff(w):
                    return np.concatenate([(w[k]-pre[k]).ravel() for k in sorted(w)]).astype('float64')
                a,b=diff(actual),diff(target)
                cosine=float(a@b/max(np.linalg.norm(a)*np.linalg.norm(b),1e-20)) if examples else 1.
                relative=float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-12))
                print(task,f.name,len(examples)//2,int(fingerprint(actual)==z['after']),relative,cosine,err,flush=True)
                if cosine<.997 or relative>.08 or err>.03:raise ValueError(f'{f} outside archived transition tolerances')
                writer.restore(target)
    for hook in writer.handles:hook.remove()
    print('PASS',task,'transitions_only' if transitions_only else 'full_model',REPS*ROUNDS*len(ARMS),flush=True)
