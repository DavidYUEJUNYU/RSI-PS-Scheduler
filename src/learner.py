"""Small, real updates inside Qwen attention. Importing this module never loads weights."""
import hashlib
import math
from pathlib import Path
import numpy as np
from .author import Writer, SYS

RANK=4
SCALE=2.
LR=.001
STEPS=2
BETA=2.
TYPES=('basis','guard')
PREFIX=dict(basis='basis =',guard='alarm =')
K=3

def fingerprint(weights):
    h=hashlib.sha256()
    for k,x in sorted(weights.items()):
        h.update(k.encode())
        a=np.ascontiguousarray(x,dtype='<f4')
        if not np.isfinite(a).all():raise ValueError('nonfinite adapter')
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()

def arrays(file):
    with np.load(file,allow_pickle=False) as w:
        return {k:w[k] for k in w.files}

class OnlineWriter(Writer):
    def __init__(self,path):
        super().__init__(path)
        t=self.t
        self.net.requires_grad_(False)
        self.adapt={}
        self.handles=[]
        self.enable=True
        for layer in (26,27):
            for proj in ('q_proj','v_proj'):
                block=getattr(self.net.model.layers[layer].self_attn,proj)
                name=str(layer)+'_'+proj
                a=t.nn.Parameter(t.empty(RANK,block.in_features,device=self.net.device,dtype=t.float32))
                b=t.nn.Parameter(t.empty(block.out_features,RANK,device=self.net.device,dtype=t.float32))
                self.adapt[name+'_A']=a
                self.adapt[name+'_B']=b
                def add(module,args,out,a=a,b=b):
                    if not self.enable:return out
                    linear=t.nn.functional.linear
                    return out+(linear(linear(args[0].float(),a),b)*SCALE).to(out.dtype)
                self.handles.append(block.register_forward_hook(add))
        self.info.update(rank=RANK,scale=SCALE,lr=LR,steps=STEPS,beta=BETA,locations=list(self.adapt),
                         trainable=sum(v.numel() for v in self.adapt.values()),width=K,batch=2*K,diagnosis_batch=1)
        self.reset(123)

    def reset(self,seed):
        t=self.t
        rng=t.Generator(device='cpu').manual_seed(seed)
        with t.no_grad():
            for name,v in self.adapt.items():
                if name.endswith('_A'):
                    v.copy_(t.randn(v.shape,generator=rng)*.02)
                else:v.zero_()
        self.enable=True

    def snapshot(self):
        return {k:p.detach().cpu().numpy().copy() for k,p in self.adapt.items()}

    def restore(self,w):
        if self.adapt.keys()!=w.keys():raise ValueError('adapter shape')
        with self.t.no_grad():
            for k,p in self.adapt.items():p.copy_(self.t.from_numpy(w[k]))
        self.enable=True

    def prompt_ids(self,q,prefix):
        formatted=self.token.apply_chat_template([{'role':'system','content':SYS},{'role':'user','content':q}],
                                                tokenize=False,add_generation_prompt=True)+prefix
        return self.token(formatted)['input_ids']

    def likelihood(self,examples):
        # Only form the output projection at supervised code positions, not the whole prompt.
        t=self.t
        examples=[(self.prompt_ids(q,PREFIX[k]),tokens) for k,q,tokens in examples]
        width=max(len(p)+len(y)-1 for p,y in examples)
        tokens=t.full((len(examples),width),self.token.eos_token_id,dtype=t.long,device=self.net.device)
        mask=t.zeros_like(tokens)
        for r,(p,y) in enumerate(examples):
            a=p+y[:-1]
            tokens[r,:len(a)]=t.tensor(a,device=tokens.device)
            mask[r,:len(a)]=1
        h=self.net.model(input_ids=tokens,attention_mask=mask,use_cache=False).last_hidden_state
        result=[]
        for r,(p,y) in enumerate(examples):
            w=self.net.lm_head(h[r,len(p)-1:len(p)-1+len(y)]).float()
            result.append(-t.nn.functional.cross_entropy(w,t.tensor(y,device=w.device),reduction='mean'))
        return t.stack(result).reshape(-1,2)

    def learn(self,examples):
        t=self.t
        if not examples:return dict(start=[],finish=[],loss=[],grad_norm=[])
        params=list(self.adapt.values())
        opt=t.optim.AdamW(params,lr=LR,weight_decay=0.)
        with t.no_grad():pre=self.likelihood(examples).detach()
        losses=[];norms=[]
        for _ in range(STEPS):
            opt.zero_grad(set_to_none=True)
            z=self.likelihood(examples)-pre
            margin=z[:,0]-z[:,1]
            loss=-t.nn.functional.logsigmoid(BETA*margin).mean()
            loss.backward()
            norms.append(t.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True).item())
            opt.step()
            losses.append(loss.item())
        opt.zero_grad(set_to_none=True)
        with t.no_grad():post=self.likelihood(examples)
        return dict(start=pre.cpu().tolist(),finish=post.cpu().tolist(),loss=losses,grad_norm=norms)

    def code(self,queries,seed):
        xs=self.batch([(queries[k],PREFIX[k]) for k in TYPES for _ in range(K)],48,seed)
        return dict(basis=xs[:K],guard=xs[K:])
