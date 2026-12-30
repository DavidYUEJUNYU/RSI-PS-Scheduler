"""Decide between two candidate edits without evaluating either. Report every pair.
The held environment supplies losses for scoring after blind decisions; never feeds the predictions.
"""
from pathlib import Path
import numpy as np
from . import splits as cfg
from .io import arrays
from .bench import utility
from .challenge import WIDTH, NGRIDS

EPS=1.e-7
HEADINGS=('chance','regret','absolute_gain','cost_gain','risk_gain','accuracy','tied_forecast','cost','unsafe')

def choice(losses, scores, pairs=None):
    # losses is (3, options, partners) after averaging independent panels.
    # scores can have arbitrary leading dimensions, e.g. repetitions x methods.
    loss, cost, bad=losses
    if pairs is None:
        i,j=np.triu_indices(loss.shape[0],k=1)
        i,j=i[:,None],j[:,None]
        partner=np.arange(loss.shape[1])[None,:]
    else:
        # Exactly two strongest witnesses per confirmed substitution pair.
        i,j,k,l=pairs.T
        i,j,partner=i[:,None],j[:,None],np.stack((k,l),1)
    difference=scores[...,i,partner]-scores[...,j,partner]
    p=(difference>EPS)+.5*(np.abs(difference)<=EPS)
    def avg(z):return z.mean(axis=(-1,-2))
    gain,physical,violations=[x[j,partner]-x[i,partner] for x in losses]
    chance=np.broadcast_to(.5*avg(np.abs(gain)),scores.shape[:-2])
    benefit=avg((p-.5)*gain)
    # Exact ties in the objective contribute half credit. A printed small gap
    # may still be non-zero. The tolerance on scores follows 04_diagnostics.
    credit=avg(.5+(p-.5)*np.sign(gain))
    actions=avg((p-.5)*physical)
    safety=avg((p-.5)*violations)
    actual=avg(p*cost[i,partner]+(1.-p)*cost[j,partner])
    risk=avg(p*bad[i,partner]+(1.-p)*bad[j,partner])
    reg=chance-benefit
    assert np.all(reg>=-1e-12)
    return np.stack((chance,reg,benefit,actions,safety,credit,avg(np.abs(difference)<=EPS),actual,risk),-1)

def repair(root,task):
    from .stats import contrast,mean_ci
    base=Path(root)/task
    predicted=arrays(base/'predict'/'scores.npz')
    odds=arrays(base/'odds'/'scores.npz')
    fields={'score':predicted['methods'].tolist(),'decoder':odds['methods'].tolist(),'text':['frozen']}
    panels={'all':[],'cross':[]}
    sizes={k:[] for k in panels}
    for g in range(NGRIDS):
        data=arrays(base/'rectangles'/f'block{g}.npz')
        text=arrays(base/'teacher_text'/f'grid_{g}.npz')['scores']
        s=data['status']
        m=np.stack([utility(s).mean(0),s[...,0].mean(0),(s[...,2]>1.+1e-10).mean(0)])
        for role in range(2):
            score=predicted['scores'][:,g]
            if role:score=score.swapaxes(-1,-2)
            tests=dict(score=score,decoder=odds['scores'][:,g,:,role],text=text[role][None,None])
            losses=m if not role else m.swapaxes(-1,-2)
            for key in panels:
                subset=data['pairs'+str(role)] if key=='cross' else None
                sizes[key].append(len(subset)*2 if subset is not None else WIDTH*WIDTH*(WIDTH-1)//2)
                panels[key].append({kind:choice(losses,z,subset) for kind,z in tests.items()})
    report={}
    for key,records in panels.items():
        result=dict(decisions=sum(sizes[key]),per_grid_role=sizes[key])
        for family,labels in fields.items():
            mat=np.stack([r[family] for r in records])
            avg=mat.mean(0)
            detail={}
            for j,tag in enumerate(labels):
                values=avg[:,j,:]
                d={name:float(v) for name,v in zip(HEADINGS,values.mean(0))}
                if d['chance']>0:
                    d['reduction']=100.*d['absolute_gain']/d['chance']
                    if family!='text':
                        d['mean_reduction_ci']=mean_ci(100.*values[:,2]/d['chance'])[1:]
                d['role']=mat[:,:,j].reshape(NGRIDS,2,len(values),len(HEADINGS)).mean((0,2)).tolist()
                if family!='text':
                    d['regret_by_rep']=values[:,1].tolist()
                    if j>0:d['full_minus_control_benefit_pp']=contrast(avg[:,0,2],values[:,2],inc=True)
                detail[tag]=d
            result[family]=detail
        report[key]=result
    return report
