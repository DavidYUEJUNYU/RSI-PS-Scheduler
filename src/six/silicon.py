"""Re-execute precommitted FIFO tapes with the local Qwen model on one board.
This benchmark never emulates the latency of four concurrent machines.
"""
import time,os,sys,random,hashlib,json,ctypes
import numpy as np
from pathlib import Path
from . import splits as cfg
from .io import utc,arrays,dump,write,read,sha
from .service import prefix,execute
from .evaluation import policies
from .experiment import check,done,is_complete
from .meter import Window,Sensor
SCENES=('low','mid','high')
METHODS=('base','v5','online_12')
SECONDS=15
def wall_power():
    if os.name!='nt':return None
    class State(ctypes.Structure):
        _fields_=[('ac',ctypes.c_uint8),('flag',ctypes.c_uint8),('level',ctypes.c_uint8),
                  ('status',ctypes.c_uint8),('time',ctypes.c_uint32),('full',ctypes.c_uint32)]
    x=State()
    if ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(x)):return x.ac
    return None
def ready(dev):
    if wall_power()==0:raise RuntimeError('Local machine is on battery; resume on AC power')
    # Only user-space duty cycling. No firmware, fan or clock adjustments.
    if dev.read()[2] and dev.read()[2]>=83:
        while dev.read()[2]>72:time.sleep(4.)

def plan(root,out,reproduce=False):
    root=Path(root);out=Path(out)
    check(out,'physical_tapes')
    loc=out/'gpu'/'hardware_plan'
    src=root/'gpu'/'validation'/'book.json.gz'
    book=read(src);db=policies(book['db'])
    info=dict(source=sha(src),duration_s=SECONDS,tasks=[],utc=utc())
    order=list(range(cfg.REPS*len(SCENES)))
    random.Random(38754).shuffle(order)
    for k in order:
        r,i=divmod(k,len(SCENES));sc=SCENES[i];seed=38000+k
        inputs=prefix(sc,seed,SECONDS)
        names=list(METHODS)
        # All methods see identical prompts, lengths, temporal order and groups.
        random.Random(990170+k).shuffle(names)
        block=dict(k=k,rep=r,scene=sc,seed=seed,n=len(inputs[0]),tms=inputs[0].tolist(),
                   sizes=inputs[1].tolist(),groups=inputs[2].tolist(),order=names,tapes={})
        for name in names:
            idx=book['picked'][r][name]
            tape=execute(inputs,db[idx])
            tape.update(idx=idx)
            block['tapes'][name]=tape
        info['tasks'].append(block)
    if reproduce:
        x=read(root/'gpu'/'hardware_plan'/'plan.json.gz')
        assert info['source']==x['source'] and len(info['tasks'])==len(x['tasks'])
        for row,other in zip(info['tasks'],x['tasks']):
            for name in METHODS:
                for field in ('cards','dispatch','decodes','kernels','idx'):
                    assert row['tapes'][name][field]==other['tapes'][name][field]
                for field in ('active_J','raw','service_E1000'):
                    np.testing.assert_allclose(row['tapes'][name][field],other['tapes'][name][field],atol=1e-8,rtol=1e-12)
    write(loc/'plan.json.gz',info);done(loc)
    print('Physical plan',len(info['tasks']),sum(v['n'] for v in info['tasks']),'jobs per method',flush=True)

class Runner:
    def __init__(self,path):
        os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
        import torch as t
        import transformers
        from transformers import AutoModelForCausalLM
        assert t.cuda.is_available()
        t.set_num_threads(2)
        self.net=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,
                    torch_dtype=t.float16,attn_implementation='sdpa').to('cuda').eval().requires_grad_(False)
        self.t=t
        self.pos=t.arange(1300,device='cuda')
        self.version=dict(torch=str(t.__version__),transformers=transformers.__version__,device=t.cuda.get_device_name(0),
                          attn='sdpa',precision='fp16')
    def prompts(self,sizes,seed):
        rng=np.random.default_rng(46400+int(seed))
        return [self.t.tensor(rng.integers(500,130000,size=(1,x),dtype=np.int64),device='cuda') for x in sizes]
    def merge(self,live,add):
        if live is None:return add
        t=self.t
        width=max(live.get_seq_length(),add.get_seq_length())
        def extend(k):
            delta=width-k.shape[2]
            return k if delta==0 else t.nn.functional.pad(k,(0,0,delta,0))
        for a,b in ((live.key_cache,add.key_cache),(live.value_cache,add.value_cache)):
            for i in range(len(a)):a[i]=t.cat((extend(a[i]),extend(b[i])),dim=0)
        live._seen_tokens=width
        return live
    def trim(self,live,width):
        if not width:return None
        for a in (live.key_cache,live.value_cache):
            for i in range(len(a)):a[i]=a[i][1:,:,-width:,:]
        live._seen_tokens=width
        return live
    def next_token(self,h):
        return self.net.lm_head(h.last_hidden_state[:,-1]).argmax(-1,keepdim=True)
    def one(self,ops,prompts,sizes,predicted):
        t=self.t
        memory=None
        token=None
        offset=0;padded=0;real=0;live=[];times=[];positions=None;mask=None
        for z in ops:
            if z>=0:
                o=self.net.model(input_ids=prompts[z],use_cache=True)
                y=self.next_token(o)
                predicted[z].append(y[0,0])
                memory=self.merge(memory,o.past_key_values)
                del o
                token=y if not live else t.cat((token,y))
                live.append(z)
                times.append(sizes[z])
                positions=None
            else:
                assert 1<=len(live)<=16
                width=max(times)
                if positions is None:
                    positions=t.tensor(times,dtype=t.long,device='cuda')[:,None]
                    mask=None
                    if min(times)<width:
                        # Left pads are invisible. One query per row, all real cache slots precede it.
                        pad=self.pos[:width+1][None,:] < (width-positions)
                        mask=t.zeros((len(live),1,1,width+1),dtype=t.float16,device='cuda')
                        mask.masked_fill_(pad[:,None,None,:],t.finfo(t.float16).min)
                padded+=width*len(live);real+=sum(times)
                o=self.net.model(input_ids=token,position_ids=positions,attention_mask=mask,
                        past_key_values=memory,use_cache=True)
                token=self.next_token(o)
                memory=o.past_key_values
                del o
                for j,u in enumerate(live):
                    predicted[u].append(token[j,0]);times[j]+=1
                if times[0]>=sizes[live[0]]+127:
                    live.pop(0);times.pop(0)
                    memory=self.trim(memory,max(times,default=0))
                    token=token[1:] if live else None
                    positions=None
                else:
                    positions=positions+1
                    if mask is not None:mask=t.nn.functional.pad(mask,(0,1))
        assert not live
        return padded,real
    def run(self,cards,prompts,sizes):
        t=self.t
        predicted=[[] for _ in sizes]
        padded=0;real=0
        with t.inference_mode():
            for seq in cards:
                pad,n=self.one(seq,prompts,sizes,predicted)
                padded+=pad;real+=n
            assert all(len(r)==128 for r in predicted)
            ids=t.stack([t.stack(row) for row in predicted]).cpu().numpy().astype(np.int32)
        assert ids.min()>=0 and ids.max()<self.net.config.vocab_size
        return ids,padded,real

    def verify(self):
        # Different prompt lengths, unequal decode ages, padding, asynchronous
        # entry and subsequent shrink. Compare against individual full prefixes.
        sizes=[256,1024,512,256]
        jobs=self.prompts(sizes,177)
        cards=[[0]+[-1]*3+[1]+[-1]*9+[2]+[-1]*97+[3]+[-1]*127]
        t=self.t
        ids,pad,real=self.run(cards,jobs,sizes)
        rows=[]
        with t.inference_mode():
            for j,s in enumerate(sizes):
                cat=t.cat((jobs[j],t.tensor(ids[j:j+1,:-1],dtype=t.long,device='cuda')),1)
                h=self.net.model(input_ids=cat,use_cache=False)
                z=self.net.lm_head(h.last_hidden_state[0,s-1:]).float()
                y=t.tensor(ids[j].astype(np.int64),device='cuda')
                diff=z.max(-1).values-z.gather(1,y[:,None])[:,0]
                rows.append(dict(n=128,same=int((z.argmax(-1)==y).sum()),max_greedy_gap=float(diff.max()),
                    p95_gap=float(t.quantile(diff,.95))))
        # Numerical ties are common when comparing FP16 kernels of different shapes.
        assert min(v['same'] for v in rows)>=115 and max(v['max_greedy_gap'] for v in rows)<=1.,rows
        return dict(rows=rows,pad=pad,real=real)
def run(root,model,smoke=False):
    root=Path(root)
    phase='physical_smoke' if smoke else 'physical_replay'
    check(root,phase,model)
    meter=Sensor()
    try:
        ready(meter)
        data=None if smoke else read(root/'gpu'/'hardware_plan'/'plan.json.gz')
        w=Runner(model);t=w.t
        loc=root/'gpu'/('hardware_smoke' if smoke else 'hardware')
        now=utc()
        result=w.verify()
        print('GPU self-check',result,flush=True)
        if smoke:
            from .bench import policy
            inputs=prefix('low',9655,4)
            tape=execute(inputs,policy('gpu'))
            lengths=inputs[1].tolist()
            x=w.prompts(lengths,9655)
            t.cuda.synchronize()
            with Window(meter) as win:
                y,pad,n=w.run(tape['cards'],x,lengths)
                t.cuda.synchronize()
            power=win.result()
            write(loc/'smoke.json',dict(when=now,version=w.version,check=result,energy=power,
                   n=len(lengths),sequence_shape=y.shape,logical=n,padded=pad,
                   vram_mib=t.cuda.max_memory_allocated()/2**20))
            print('GPU smoke',len(lengths),y.shape,power['t1'],power['delta_J'],power['integral_J'],
                  'max MiB',t.cuda.max_memory_allocated()/2**20,flush=True)
            return
        assert is_complete(root/'gpu'/'hardware_plan')
        write(loc/('check_'+now.replace(':','').replace('+','_')+'.json'),
              dict(when=now,version=w.version,check=result,plan=sha(root/'gpu'/'hardware_plan'/'plan.json.gz')))
        for group in data['tasks']:
            trace=loc/f"block{group['k']:02}"
            if is_complete(trace):continue
            # Restart a complete paired block if interrupted; never replace an already sealed one.
            jobs=w.prompts(group['sizes'],group['seed'])
            outputs={}
            for a in group['order']:
                ready(meter)
                t.cuda.empty_cache()
                t.cuda.reset_peak_memory_stats()
                t.cuda.synchronize()
                tv=group['tapes'][a]
                stamp=utc()
                with Window(meter,auxiliary=True) as win:
                    s=time.perf_counter()
                    y,pad,n=w.run(tv['cards'],jobs,group['sizes'])
                    t.cuda.synchronize()
                    elapsed=time.perf_counter()-s
                power=win.result()
                assert power['integral_J'] is not None and power['integral_J']>0
                outputs[a]=y
                write(trace/(a+'.json.gz'),dict(when=stamp,method=a,idx=tv['idx'],k=group['k'],
                     n=group['n'],requests=group['n'],tokens=int(y.size),elapsed=elapsed,power=power,
                     padded_context=pad,actual_context=n,output_sha256=hashlib.sha256(y.astype('<i4').tobytes()).hexdigest(),
                     peak_vram_mib=t.cuda.max_memory_allocated()/2**20))
                print('BOARD',group['k'],group['scene'],a,group['n'],'seconds',round(elapsed,3),
                      'integrated J',round(power['integral_J'],2),'delta J',power['delta_J'],flush=True)
            dump(trace/'output_tokens.npz',**outputs)
            done(trace)
    finally:meter.close()

def board_data(root):
    root=Path(root)/'gpu'
    info=read(root/'hardware_plan'/'plan.json.gz')
    assert is_complete(root/'hardware_plan')
    out=np.full((cfg.REPS,len(SCENES),len(METHODS),12),np.nan)
    for g in info['tasks']:
        folder=root/'hardware'/f"block{g['k']:02}"
        assert is_complete(folder)
        tokens=arrays(folder/'output_tokens.npz')
        for a in g['order']:
            x=read(folder/(a+'.json.gz'))
            p=x['power'];q=np.array(p['data'],dtype=float)
            t=q[:,0];v=q[:,2]
            assert t[0]>=0 and np.all(np.diff(t)>0)
            E=float(np.trapz(v,t))
            assert abs(E-p['integral_J'])<1.e-6 and g['n']*128==x['tokens']
            y=tokens[a]
            assert y.shape==(g['n'],128) and hashlib.sha256(y.astype('<i4').tobytes()).hexdigest()==x['output_sha256']
            if p['delta_J'] is not None:assert abs((q[-1,1]-q[0,1])-p['delta_J'])<1.e-6
            if 'auxiliary' in p:
                extra=np.array(p['auxiliary'],dtype=float)
                assert len(extra)==len(q) and np.all(np.diff(extra[:,0])>0)
            assert x['k']==g['k'] and x['method']==a and x['n']==g['n']
            assert np.all((y>=0)&(y<151936))
            assert x['idx']==g['tapes'][a]['idx']
            f=1000/x['tokens']
            out[g['rep'],SCENES.index(g['scene']),METHODS.index(a)]=(
                E*f,p['delta_J']*f if p['delta_J'] is not None else np.nan,x['elapsed']*f,
                x['tokens'],g['tapes'][a]['kernels'],x['actual_context'],x['padded_context'],
                float((y==tokens['base']).mean()),q[:,3].max(),x['peak_vram_mib'],v.mean(),g['tapes'][a]['active_J']*f)
    assert np.isfinite(out[:,:,:,0]).all()
    return out
