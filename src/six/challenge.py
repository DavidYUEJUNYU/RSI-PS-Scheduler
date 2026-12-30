"""Unseen pairs of programs, independently executed. No calibration or test label enters the model."""
import time,random,hashlib
from pathlib import Path
from contextlib import ExitStack
import numpy as np
from . import splits as cfg
from .generate import path_for
from .semantic import uniform,ids,Head,normalized,allowed,FREE,VOCAB,PROBES
from .io import write,read,dump,arrays,sha,telemetry
from .experiment import done,is_complete,check
from .evidence import panel_stats
from .reversal import measure,contrasts
from .controls import replay_head
from .bench import Panel
from .writer import TEMP,EPS,ROLE,AMP,SCALE
from .evaluation import compare_payload
NGRIDS=3
WIDTH=32
METHODS=('both','shuffle','mask','ones','polarity','surface','flip','sign','reverse','uniform_points')
def held_out(root,task):
    seen=set()
    for r in range(cfg.REPS):
        for arm in cfg.LIVE+(('fresh2','gpu2','cache2') if task=='pack' else ()):
            p=cfg.folders(root,task,r)/arm
            assert is_complete(p)
            for q in read(p/'history.json.gz')['history']:
                for v in q['grid']:seen.update(v)
    grids=[]
    for g in range(NGRIDS):
        stream=uniform(775190+100*cfg.TASKS.index(task)+g,WIDTH*3)
        grid=[[],[]]
        for pair in stream:
            for k,s in enumerate(pair):
                if s not in seen and len(grid[k])<WIDTH:
                    seen.add(s);grid[k].append(s)
        assert all(len(v)==WIDTH for v in grid)
        grids.append(grid)
    return grids

def matrices(h,grid):
    r,g=h.responses(grid)
    s=(r@normalized(h.cross[2])[:,None]+(g@normalized(h.cross[3]))[None,:])/PROBES
    c=(r*h.weights())@g.T/PROBES
    return AMP*s+SCALE*c
def models(root,task,r):
    src=cfg.folders(root,task,r)/'online'
    log=read(src/'history.json.gz')
    state=arrays(path_for(root,task,r,'online'))
    h=Head.from_state(state)
    for name in METHODS:
        if name in ('shuffle','sign','reverse'):
            yield name,replay_head(log,state['obs'],name)
        elif name=='uniform_points':
            from .semantic import probes
            yield name,replay_head(log,np.vstack((probes(),np.zeros((8,PROBES)))))
        else:
            h.component=name
            yield name,h
def challenge_pred(root,out,tasks,reproduce=False):
    root,out=Path(root),Path(out)
    check(out,'challenge_predict_'+'_'.join(tasks))
    for task in tasks:
        loc=out/task/'predict'
        if not reproduce and is_complete(loc):continue
        grids=held_out(root,task)
        pred=np.empty((cfg.REPS,NGRIDS,len(METHODS),WIDTH,WIDTH))
        for r in range(cfg.REPS):
            for j,(name,h) in enumerate(models(root,task,r)):
                for g,grid in enumerate(grids):pred[r,g,j]=matrices(h,grid)
            if r%4==3:print('PREFERENCE',task,r+1,flush=True)
        payload=dict(grid=np.array(grids),scores=pred,methods=np.array(METHODS))
        if reproduce:compare_payload(payload,arrays(root/task/'predict'/'scores.npz'))
        dump(loc/'scores.npz',**payload);done(loc)

def code_logits(w,task,items):
    # Teacher forcing yields the base distribution for each token. No partner
    # appears in ordinary Qwen text. The optional textual control supplies one.
    t=w.t
    contexts=[(w.words(task,k,note),ids(s)) for k,s,note in items]
    seq=[p+[w.lex[j] for j in x[:-1]] for p,x in contexts]
    width=max(map(len,seq));dev=w.net.device
    tok=t.tensor([q+[w.token.eos_token_id]*(width-len(q)) for q in seq],device=dev)
    ix=t.tensor([[len(p)-1+j for j in FREE] for p,x in contexts],device=dev)
    with t.no_grad():
        h=w.net.model(input_ids=tok,use_cache=False).last_hidden_state
        z=h[t.arange(len(items),device=dev)[:,None],ix]
        logits=t.nn.functional.linear(z,w.dictionary).float()/TEMP
    return logits.cpu().numpy()
def logprob(z):
    e=np.exp(z-np.max(z,axis=-1,keepdims=True))
    return np.log((1.-EPS)*e/e.sum(axis=-1,keepdims=True)+EPS/e.shape[-1])

def plain(logits,code):
    q=ids(code)
    return sum(float(logprob(logits[j,list(allowed(q[:k]))].astype(float))[allowed(q[:k]).index(q[k])])
               for j,k in enumerate(FREE))

def scores_lm(g,grid,h,role):
    # Every role is evaluated as a possible repair in the context of the other one.
    # In sequential unprompted deployment, only the revised gate sees a new rank.
    C=len(grid[role]);K=len(grid[1-role])
    z=np.empty((C,K))
    V=np.stack([h.residual(role,s,AMP,SCALE) for s in grid[1-role]])/PROBES
    for i,s in enumerate(grid[role]):
        seq=ids(s)
        total=np.zeros(K)
        for j,m in enumerate(FREE):
            q=seq[:m]
            opts=allowed(q)
            diff=np.stack([h.local.vector(role,q+(n,))-h.local.vector(role,q) for n in opts])
            adj=(V@diff.T).clip(-5.,5.)
            u=adj+g[i,j,list(opts)].astype(np.float64)
            total+=logprob(u)[:,opts.index(seq[m])]
        z[i]=total
    return z

def textual(w,task,grid):
    z=np.empty((2,WIDTH,WIDTH))
    for role in (0,1):
        jobs=[(role,q,'Partner '+ROLE[1-role]+' = '+s+'.') for q in grid[role] for s in grid[1-role]]
        for start in range(0,len(jobs),20):
            batch=jobs[start:start+20]
            g=code_logits(w,task,batch)
            for j,l in enumerate(g):
                i,k=divmod(start+j,WIDTH)
                z[role,i,k]=plain(l,batch[j][1])
    return z

def raw_model(root,model,tasks,begin=0,end=cfg.REPS,text_only=False):
    # Only stores predictions, no GPU needed to independently score them.
    from .training import load_writer,restore
    root=Path(root)
    check(root,'challenge_model_'+'_'.join(tasks),model)
    w=load_writer(model)
    for task in tasks:
        assert is_complete(root/task/'predict')
        folder=root/task/('teacher_text' if text_only else 'teacher')
        grids=arrays(root/task/'predict'/'scores.npz')['grid'].tolist()
        if is_complete(folder):continue
        if text_only:
            w.reset(7)
            for i,grid in enumerate(grids):
                name=folder/f'grid_{i}.npz'
                if name.exists():continue
                start=time.perf_counter()
                dump(name,scores=textual(w,task,grid))
                print('Text partner',task,i,round(time.perf_counter()-start,2),flush=True)
            done(folder);continue
        for r in range(begin,end):
            p=folder/f'r{r:02}.npz'
            if p.exists():continue
            restore(w,path_for(root,task,r,'online'))
            jobs=[(role,q,'') for grid in grids for role in (0,1) for q in grid[role]]
            z=np.concatenate([code_logits(w,task,jobs[i:i+16]) for i in range(0,len(jobs),16)])
            dump(p,logits=z.reshape(NGRIDS,2,WIDTH,len(FREE),len(VOCAB)))
            print('Teacher',task,r,flush=True)
        if all((folder/f'r{r:02}.npz').exists() for r in range(cfg.REPS)):done(folder)

def actual_pred(root,out,tasks,reproduce=False):
    root,out=Path(root),Path(out)
    check(out,'challenge_odds_'+'_'.join(tasks))
    for task in tasks:
        loc=out/task/'odds'
        if not reproduce and is_complete(loc):continue
        assert is_complete(root/task/'predict') and is_complete(root/task/'teacher')
        grids=arrays(root/task/'predict'/'scores.npz')['grid'].tolist()
        keep=METHODS[:7]
        odds=np.empty((cfg.REPS,NGRIDS,len(keep),2,WIDTH,WIDTH))
        for r in range(cfg.REPS):
            z=arrays(root/task/'teacher'/f'r{r:02}.npz')['logits']
            for j,(name,h) in enumerate(models(root,task,r)):
                if j>=len(keep):break
                for g,grid in enumerate(grids):
                    for role in (0,1):odds[r,g,j,role]=scores_lm(z[g,role],grid,h,role)
            if r%4==3:print('ODDS',task,r+1,flush=True)
        payload=dict(scores=odds,methods=np.array(keep))
        if reproduce:compare_payload(payload,arrays(root/task/'odds'/'scores.npz'))
        dump(loc/'scores.npz',**payload);done(loc)
def trial(root,out,tasks,workers=6,reproduce=False):
    root,out=Path(root),Path(out)
    check(out,'challenge_replay_'+'_'.join(tasks))
    for task in tasks:
        loc=out/task/'rectangles';area=root/task
        if not reproduce and is_complete(loc):continue
        assert all(is_complete(area/name) for name in ('predict','odds','teacher_text'))
        pred=arrays(area/'predict'/'scores.npz')
        odds=arrays(area/'odds'/'scores.npz')
        for i,grid in enumerate(pred['grid'].tolist()):
            with ExitStack() as st:
                ps=[st.enter_context(Panel(task,x,workers=workers,limit=0)) for x in cfg.witnesses(task,i)]
                stats,dig=panel_stats(ps,grid)
            lang=arrays(area/'teacher_text'/f'grid_{i}.npz')['scores']
            data=dict(status=stats,behavior=dig)
            for role,idx in enumerate(contrasts(stats)):
                assert len(idx),'no confirmed reversal'
                def avg(s):return measure(s,idx).mean(axis=0)
                base=pred['scores'][:,i]
                if role:base=base.swapaxes(-1,-2)
                after=odds['scores'][:,i,:,role]
                data['pairs'+str(role)]=idx
                data['value'+str(role)]=np.array([[avg(m) for m in row] for row in base])
                data['odds'+str(role)]=np.array([[avg(m) for m in row] for row in after])
                data['text'+str(role)]=avg(lang[role])
            file=f'block{i}.npz'
            if reproduce:compare_payload(data,arrays(area/'rectangles'/file))
            dump(loc/file,**data)
            print('WITNESSES',task,i,len(data['pairs0']),len(data['pairs1']),flush=True)
        done(loc)
