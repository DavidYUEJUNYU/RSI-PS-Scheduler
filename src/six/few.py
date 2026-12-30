"""Two rounds of adaptation after source-only zero-shot codes have been sealed."""
import time
from pathlib import Path
from contextlib import ExitStack
from . import splits as cfg
from .bench import Panel
from .training import load_writer,restore,put_weights,live,Head
from .experiment import check,done,is_complete
from .generate import draw_dir,path_for
from .probes import sample
from .io import write,read,sha,telemetry
def adapt(root,model,begin=0,end=cfg.REPS,workers=6):
    root=Path(root)
    assert all(is_complete(draw_dir(root,'pack',r,'zero')) for r in range(cfg.REPS))
    check(root,'target_few',model)
    w=load_writer(model)
    for r in range(begin,end):
        with ExitStack() as stack:
            split=cfg.ranges('pack',r)
            panels=[stack.enter_context(Panel('pack',v,workers=workers,limit=640)) for v in split]
            for arm,source in [('fresh2',None),('gpu2','gpu'),('cache2','cache')]:
                p=cfg.folders(root,'pack',r)/arm
                if is_complete(p):continue
                for b in panels:b.keep.clear()
                before=sum(b.unique for b in panels)
                with telemetry(p/'power.json'):
                    initial=None
                    # Transfer LoRA only. All three conditions begin with an empty
                    # target response model and exactly the same target observations.
                    if source:
                        src=path_for(root,source,r,'online')
                        restore(w,src)
                        h=Head(sample('pack',[s[0] for s in split]))
                        initial=p/'initial.npz'
                        put_weights(w,h,initial)
                    x=live(w,p,'pack',panels,cfg.seed('pack',r),arm='adapt',rounds=2,
                           n=cfg.WIDTH,init=initial,quiet=True)
                    x.update(transfer_source=source,source_sha=sha(src) if source else None)
                    write(p/'history.json.gz',x)
                    write(p/'effort.json',dict(accepted=sum(d['parent']!=d['child'] for d in x['history']),
                        updates=sum(d['gradient']['steps'] for d in x['history']),
                        logical_episodes=x['evaluation_budget'],probe_episodes=8,
                        uncached_panel_runs=sum(a.unique for a in panels)-before))
                done(p)
                print('ADAPT',r,arm,round(x['elapsed_s'],2),flush=True)
