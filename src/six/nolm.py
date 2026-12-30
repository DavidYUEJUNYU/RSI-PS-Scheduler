"""Adaptive non-language control and held-out zero-evaluation selection. Protocol 09."""
import os
if __name__=='__main__':
    for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
        os.environ[k]='1'
from contextlib import ExitStack
from pathlib import Path
import numpy as np
import time
from . import splits as cfg
from .bench import Panel,utility,winner
from .evaluation import registers,policies,validate_one,compare_payload,score_unique
from .experiment import check,is_complete,done
from .writer import AMP,SCALE,EPS
from .challenge import matrices
from .generate import get_arms, path_for
from .semantic import allowed,FREE,FIXED,line,draw,uniforms,Head,audit_rows
from .evidence import START,combine,choose,labels,examples,panel_stats
from .io import arrays,write,read,dump,sha
from .probes import sample

METHODS=['online','frozen','lora','head','uniform','masked','shuffle']
FRESH=('adaptive','adaptive_add','shared','shared_add')
def random_write(state,n,seed,parent=None):
    # Sequence decoder with a flat base logit vector. No model runtime or tokenizer.
    u=uniforms(seed,2*n)
    out=[]
    for r in (0,1):
        for i in range(n):
            partner=parent[1-r] if parent else (None if not r else out[i]['code'])
            control=state.residual(r,partner,AMP,SCALE)
            explore=.5 if parent and i>=n//2 else 0.
            prefix=[];probs=[]
            for j,k in enumerate(FREE):
                assert k==len(prefix)
                options=allowed(prefix)
                adj=np.clip(state.delta(r,prefix,control),-5.,5.)
                x=np.exp(adj-adj.max())
                prob=(1.-EPS)*x/x.sum()+EPS/len(options)
                if explore:prob=(1.-explore)*prob+explore/len(options)
                probs.append(prob.tolist())
                prefix.append(options[draw(prob,u[n*r+i][j])])
                if k+1 in FIXED:prefix.append(FIXED[k+1])
            out.append(dict(code=line(prefix),role=r,partner=partner,p=probs))
    audit_rows(out,seed,n)
    return out
def get_pairs(rows):
    n=len(rows)//2
    return [[a['code'],b['code']] for a,b in zip(rows[:n],rows[n:])]

def fit_one(t,r,workers):
    split=cfg.ranges(t,r)
    h=Head(sample(t,[p[0] for p in split]))
    parent=START;history=[]
    with ExitStack() as st:
        panels=[st.enter_context(Panel(t,rg,workers=workers,limit=650)) for rg in split]
        for j in range(cfg.STEPS):
            seed=cfg.seed(t,r)*37+j*2+501
            for panel in panels:panel.run([parent])
            rows=random_write(h,cfg.WIDTH,seed,parent)
            grid=combine(rows,cfg.WIDTH,parent)
            stats,dig=panel_stats(panels,grid)
            ev=labels(stats,dig,grid)
            main,cross=examples(grid,ev)
            i,k=choose(stats)
            h.add(main,cross,grid,utility(stats))
            child=(grid[0][i],grid[1][k])
            history.append(dict(parent=parent,rows=rows,grid=grid,step=j+1,selected=[i,k],child=child,seed=seed,
                         stats=stats.tolist(),digest=dig.tolist(),evidence=ev))
            parent=child
        budget=sum(b.calls*len(b.work) for b in panels)
        assert budget==108800
        return h,dict(task=t,rep=r,logical=budget,probe_episodes=8,steps=history,panels=[list(q) for q in split])

def train(out,tasks,workers=6,reference=None):
    from .replay import identical
    out=Path(out)
    check(out,'flat_adaptive_'+'_'.join(tasks))
    for t in tasks:
        for r in range(cfg.REPS):
            folder=cfg.folders(out,t,r)/'adaptive'
            if not reference and is_complete(folder):continue
            start=time.perf_counter()
            h,d=fit_one(t,r,workers)
            if reference:
                orig=cfg.folders(reference,t,r)/'adaptive'
                assert is_complete(orig)
                old=read(orig/'history.json.gz')
                identical(d,old)
                before=arrays(orig/'head.npz')
                for key,z in h.state().items():np.testing.assert_allclose(z,before[key],atol=1e-9,rtol=1e-9)
            write(folder/'history.json.gz',d)
            dump(folder/'head.npz',**h.state())
            sec=time.perf_counter()-start
            write(folder/'time.json',dict(elapsed=sec))
            done(folder)
            print('ADAPTIVE',t,r,'adopted',sum(a['child']!=a['parent'] for a in d['steps']),round(sec,2),flush=True)

def blind(root,out,tasks,reference=None):
    from .replay import identical
    root,out=Path(root),Path(out)
    check(out,'flat_choices_'+'_'.join(tasks))
    for t in tasks:
        for r in range(cfg.REPS):
            start=time.perf_counter()
            path=cfg.folders(out,t,r)/'blind'
            if not reference and is_complete(path):continue
            p=cfg.folders(reference or out,t,r)/'adaptive'
            assert is_complete(p)
            heads={'adaptive':Head.from_state(arrays(p/'head.npz')),
                   'shared':Head.from_state(arrays(path_for(root,t,r,'online')))}
            raw=get_arms(root,t,r)
            codes={k:raw[k] for k in METHODS}
            archive={}
            for k in FRESH:
                h=heads[k.split('_')[0]];h.component='mask' if k.endswith('_add') else 'both'
                rows=random_write(h,cfg.DRAWS,cfg.drawseed(t,r))
                codes[k]=get_pairs(rows);archive[k]=rows
            guide={'online':'shared','head':'shared','masked':'shared','shared':'shared','shared_add':'shared',
                   'adaptive':'adaptive','adaptive_add':'adaptive'}
            shortlist={};scores={}
            for a,ps in codes.items():
                ix={'first':0}
                if a in guide:
                    h=heads[guide[a]]
                    z={}
                    for component in ('both','mask'):
                        h.component=component
                        arr=np.diag(matrices(h,list(zip(*ps[:cfg.PICK]))))
                        ix[component]=int(np.argmax(arr))
                        z[component]=arr.tolist()
                    scores[a]=z
                shortlist[a]=ix
            d=dict(task=t,repeat=r,seed=cfg.drawseed(t,r),programs=codes,log=archive,scores=scores,picked=shortlist)
            if reference:
                src=cfg.folders(reference,t,r)/'blind'
                assert is_complete(src)
                identical(d,read(src/'draws.json.gz'))
            write(path/'draws.json.gz',d)
            done(path)
            print('BLIND',t,r,round(time.perf_counter()-start,2),flush=True)

def seeds(t,cal):
    start=(40000 if cal else 42000)+cfg.TASKS.index(t)*400
    return range(start,start+(32 if cal else 64))

def validate(out,tasks,workers=6,reference=None):
    from .replay import identical
    out=Path(out)
    check(out,'flat_cal_'+'_'.join(tasks))
    for t in tasks:
        path=out/t/'validation'
        if not reference and is_complete(path):continue
        db,add=registers(t);rows=[]
        with Panel(t,seeds(t,True),workers=workers,limit=500) as panel:
            for r in range(cfg.REPS):
                pre=cfg.folders(reference or out,t,r)/'blind';assert is_complete(pre)
                q=read(pre/'draws.json.gz')
                ids={a:[add(p) for p in ps] for a,ps in q['programs'].items()}
                ctx=sorted({v for ix in ids.values() for v in ix[:cfg.PICK]})
                table,dig=validate_one(panel,[db[i] for i in ctx])
                inv={v:i for i,v in enumerate(ctx)}
                picks={}
                for a,ix in ids.items():
                    z=table[[inv[v] for v in ix[:cfg.PICK]]]
                    i=winner(z)
                    choices={g:ix[j] for g,j in q['picked'][a].items()}
                    choices['cal']=ix[i] if i>=0 else 0
                    picks[a]=choices
                rows.append(dict(repeat=r,ids=ids,choices=picks,used=ctx,values=table.tolist(),digests=dig,
                                 source_hash=sha(pre/'draws.json.gz')))
                if r%4==3:print('NOLM CAL',t,r+1,flush=True)
            book=dict(seeds=list(panel.seeds),scenes=panel.scenes,db=db,rows=rows)
        if reference:
            src=Path(reference)/t/'validation'
            assert is_complete(src)
            identical(book,read(src/'book.json.gz'))
        write(path/'book.json.gz',book);done(path)

def test(out,tasks,workers=6,reference=None):
    out=Path(out)
    check(out,'flat_confirm_'+'_'.join(tasks))
    for t in tasks:
        loc=out/t/'test'
        if not reference and is_complete(loc):continue
        pre=Path(reference or out)/t/'validation';assert is_complete(pre)
        book=read(pre/'book.json.gz')
        db=policies(book['db'])
        with Panel(t,seeds(t,False),workers=workers,limit=0) as panel:
            for j in range(0,len(db),512):
                fname=f'cost{j:05}.npz'
                parts=score_unique(panel,db,list(range(j,min(len(db),j+512))),False)
                if reference:compare_payload(parts,arrays(Path(reference)/t/'test'/fname))
                dump(loc/fname,**parts)
                print('NOLM TEST',t,min(j+512,len(db)),len(db),flush=True)
        write(loc/'source.json',dict(validation=sha(pre/'book.json.gz')))
        done(loc)

def outcomes(base,t):
    from .stats import contrast
    root=Path(base)/t
    path=root/'validation'/'book.json.gz'
    assert is_complete(root/'validation') and is_complete(root/'test')
    assert sha(path)==read(root/'test'/'source.json')['validation']
    book=read(path)
    files=[arrays(f) for f in sorted((root/'test').glob('cost*.npz'))]
    ids=np.concatenate([f['ids'] for f in files])
    assert ids.tolist()==list(range(len(book['db'])))
    s=np.concatenate([f['stats'] for f in files])
    v=np.concatenate([f['seed_cost'] for f in files])
    grid={}
    methods={}
    for k,part in book['rows'][0]['choices'].items():
        grid[k]={}
        methods[k]={}
        for point in ['direct',*part]:
            ix=np.array([r['ids'][k] if point=='direct' else [r['choices'][k][point]] for r in book['rows']])
            z=v[ix];val=z[...,0].mean(1)
            grid[k][point]=val
            methods[k][point]=dict(cost=float(val.mean()),saving=float(100*(1-s[ix][:,:,0].mean())),
                   unsafe=int((s[ix][:,:,2]>1.+1e-10).sum()),failure=float(z[...,1].mean()),n=ix.size)
    tests={}
    def compare(name,m,a,n,b):
        tests[name]=dict(method=m,ref=n,selection=a,other=b,**contrast(grid[m][a],grid[n][b]))
    for model in methods:
        if model!='online':
            for p in ('direct','cal','first'):
                compare('full_vs_'+model+'_'+p,'online',p,model,p)
        if 'both' in grid[model]:
            for p in ('first','cal','mask','direct'):
                compare(model+'_no_trial_vs_'+p,model,'both',model,p)
    effort=sum(read(cfg.folders(base,t,r)/'adaptive'/'time.json')['elapsed'] for r in range(cfg.REPS))
    return dict(metrics=methods,contrasts=tests,seconds=effort)
def main():
    import argparse
    from .stats import write_csv,fields
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('fit','blind','validate','test','report','verify'))
    p.add_argument('--out',type=Path,default=Path('replay/nolm'))
    p.add_argument('--source',type=Path,default=cfg.ARCHIVE)
    p.add_argument('--reference',type=Path,default=cfg.ROOT/'study6/challenger')
    p.add_argument('--tasks',nargs='+',choices=cfg.TASKS,default=cfg.TASKS)
    p.add_argument('--workers',type=int,default=7)
    a=p.parse_args()
    if not __debug__:raise RuntimeError('Assertions required')
    ref=a.reference if a.phase=='verify' else None
    if ref:assert a.out.resolve()!=ref.resolve()
    if a.phase in ('fit','verify'):train(a.out,a.tasks,a.workers,ref)
    if a.phase in ('blind','verify'):blind(a.source,a.out,a.tasks,ref)
    if a.phase in ('validate','verify'):validate(a.out,a.tasks,a.workers,ref)
    if a.phase in ('test','verify'):test(a.out,a.tasks,a.workers,ref)
    if a.phase in ('report','verify'):
        results={};rows=[]
        for t in a.tasks:
            d=outcomes(ref or a.out,t);results[t]=d
            for key,stat in d['contrasts'].items():rows.append(dict(task=t,comparison=key,**fields(stat)))
            print('Full vs adaptive non-LM',t,round(d['contrasts']['full_vs_adaptive_direct']['effect'],3),flush=True)
        write(a.out/'results.json',results);write_csv(a.out/'effects.csv',rows)
        if ref:
            from .replay import identical
            identical(results,{k:z for k,z in read(ref/'results.json').items() if k in a.tasks})
            print('Recomputed all non-language controls',flush=True)
if __name__=='__main__':main()
