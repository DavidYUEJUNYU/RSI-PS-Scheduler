"""Qwen writes short executable expressions. Score exactly the distribution used to sample."""
import math
import random
from .learner import OnlineWriter,SYS
from .safe5 import FIELDS
OPS=('+','-','*')
VOCAB=FIELDS+OPS
TEMP=1.35
EPS=.06
LR=.0016
STEPS=3
ROLE=('priority','margin')
ABOUT={'gpu':'Routing. Gain measures batch overlap. Value measures occupied slots. Cost measures unmatched work and waiting. Risk measures interruptions.',
       'cache':'Eviction. Gain measures saved price. Value measures staleness. Cost measures victim price. Risk measures recent use.'}
def prompts(task):
    msg=ABOUT[task]+' Rank alternative actions using priority. Require a positive margin before allowing a deviation. Maximize net savings under constraints. Use gain, value, cost and risk.'
    return [msg+' Write one arithmetic expression for '+k+' using three distinct variables and +, - or *.' for k in ROLE]
def allowed(prefix):
    if len(prefix)%2:return list(range(len(FIELDS),len(VOCAB)))
    return [j for j in range(len(FIELDS)) if j not in prefix]
def draw(weights,u):
    for j,p in enumerate(weights):
        u-=p
        if u<0:return j
    return len(weights)-1
def expression(seq):
    if len(seq)!=5 or not all(k in allowed(seq[:i]) for i,k in enumerate(seq)):
        raise ValueError('invalid grammar')
    return ' '.join(VOCAB[k] for k in seq)
def check_batch(rows,seed,n):
    rng=random.Random(seed)
    for r in rows:
        assert r['code']==expression(r['ids'])
        assert len(r['p'])==5
        for i,v in enumerate(r['p']):
            ids=allowed(r['ids'][:i])
            assert len(v)==len(ids) and min(v)>=0 and abs(sum(v)-1)<1e-5
            assert ids[draw(v,rng.random())]==r['ids'][i]
    assert [r['role'] for r in rows]==[i for i in (0,1) for _ in range(n)]

class Writer5(OnlineWriter):
    def __init__(self,path):
        super().__init__(path)
        t=self.t
        ids=[self.token.encode(' '+x,add_special_tokens=False) for x in VOCAB]
        assert all(len(x)==1 for x in ids)
        self.lex=[x[0] for x in ids]
        self.dictionary=self.net.lm_head.weight[self.lex,:].detach()
        for k in ('idea_limit','code_limit','batch','diagnosis_batch','width','top_p','beta'):self.info.pop(k,None)
        self.info.update(lr=LR,steps=STEPS,temperature=TEMP,uniform=EPS,lex=self.lex,system=SYS)
    def dist(self,batch):
        # Right padding keeps absolute positions for all supervised tokens unchanged.
        t=self.t
        seq=[q+[self.lex[z] for z in ids] for q,ids in batch]
        width=max(map(len,seq))
        token=t.tensor([row+[self.token.eos_token_id]*(width-len(row)) for row in seq],device=self.net.device)
        # All padded positions are strictly to the right of every readout. Causal attention.
        h=self.net.model(input_ids=token,use_cache=False).last_hidden_state
        ix=t.tensor([[len(q)-1+j for j in range(len(ids)+1)] for q,ids in batch],device=h.device)
        w=h[t.arange(len(batch),device=h.device)[:,None],ix]
        return self.t.nn.functional.linear(w,self.dictionary).float()/TEMP
    def generate(self,qs,n,seed,explore=False):
        t=self.t
        ps=[self.prompt_ids(q,k+' =') for q,k in zip(qs,ROLE)]
        rows=[dict(role=k,ids=[],p=[]) for k in (0,1) for i in range(n)]
        rng=random.Random(seed)
        uniforms=[[rng.random() for i in range(5)] for r in rows]
        with t.no_grad():
            for j in range(5):
                # Evaluate each distinct prefix only once.
                inputs=[(r['role'],tuple(r['ids'])) for r in rows]
                uniq=list(dict.fromkeys(inputs))
                lookup={}
                for start in range(0,len(uniq),16):
                    keys=uniq[start:start+16]
                    logits=self.dist([(ps[k],list(ids)) for k,ids in keys])[:,-1].cpu()
                    for (k,ids),v in zip(keys,logits):
                        options=allowed(ids)
                        probs=t.softmax(v[options],0)*(1-EPS)+EPS/len(options)
                        lookup[k,ids]=probs.tolist()
                for i,(row,key) in enumerate(zip(rows,inputs)):
                    p=lookup[key]
                    if explore and i%n>=n//2:p=[.5*v+.5/len(p) for v in p]
                    row['ids'].append(allowed(key[1])[draw(p,uniforms[i][j])])
                    row['p'].append(p)
        for r in rows:r['code']=expression(r['ids'])
        check_batch(rows,seed,n)
        return rows
    def scores(self,ps,rows):
        t=self.t
        batch=[(ps[r['role']],r['ids'][:4]) for r in rows]
        w=self.dist(batch)
        mask=[[[k not in allowed(r['ids'][:j]) for k in range(len(VOCAB))] for j in range(5)] for r in rows]
        skip=t.tensor(mask,device=w.device)
        p=t.softmax(w.masked_fill(skip,-t.inf),dim=-1)
        y=t.tensor([r['ids'] for r in rows],device=w.device)
        exact=p.gather(2,y[:,:,None]).squeeze(-1)*(1-EPS)+EPS/(~skip).sum(-1)
        return exact.log().sum(1)
    def update(self,qs,rows,examples):
        if not examples:return dict(loss=[],norm=[],initial=[],end=[])
        t=self.t
        ps=[self.prompt_ids(q,k+' =') for q,k in zip(qs,ROLE)]
        keep=list(dict.fromkeys(i for a,b in examples for i in (a,b)))
        cols=t.tensor([[keep.index(i) for i in pair] for pair in examples],device=self.net.device)
        def calc():return self.scores(ps,[rows[k] for k in keep])[cols]
        params=list(self.adapt.values())
        opt=t.optim.AdamW(params,lr=LR,weight_decay=0.)
        losses=[];norms=[]
        with t.no_grad():initial=calc().detach()
        for it in range(STEPS):
            opt.zero_grad(set_to_none=True)
            vals=calc()
            delta=vals-initial
            loss=(t.nn.functional.softplus(-.7*(delta[:,0]-delta[:,1]))-.35*vals[:,0]).mean()
            loss.backward()
            norms.append(t.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True).item())
            opt.step()
            losses.append(loss.item())
        opt.zero_grad(set_to_none=True)
        with t.no_grad():end=calc()
        return dict(loss=losses,norm=norms,initial=initial.cpu().tolist(),end=end.cpu().tolist())
