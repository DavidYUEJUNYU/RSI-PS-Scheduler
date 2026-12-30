"""Local Qwen generation, diagnostics, and actual gradients in the last two attention blocks."""
from functools import lru_cache
import math,random
import numpy as np
from ..learner import OnlineWriter,SYS
from .semantic import (FIELDS,VOCAB,FREE,FIXED,allowed,uniforms,draw,line,ids,shift,
                       audit_rows,Head,features,PROBES)
ROLE=('priority','margin')
ABOUT={
 'gpu':'Minimize energy by routing requests to occupied GPUs. Avoid extra start delay or stalls. gain is overlap, value is packing, cost is wait, risk is exposure, room is slack, load is occupancy, past is remaining service on the default GPU, loss is overload.',
 'cache':'Minimize retrieval cost at a fixed miss budget. Rank possible victims, including the incoming key. gain is a price difference, value is forecast fallback loss, cost is sqrt price, risk is reuse, room is slack, load is shadow membership, past is frequency, loss is reuse times cost.',
 'pack':'Minimize opened bins. Choose an existing bin or open a new one. gain is occupancy, value is tight fit, cost is opening, risk is wasted space, room is residual, load is pressure, past is empirical fit, loss is unusable space.'}
PROMPT='Write Python: a binary arithmetic expression if one field > another else a binary arithmetic expression. Use only the given fields and + - * /.'
ROLE_MSG=('Higher priority wins among admitted actions.','A positive margin admits an alternative.')
TEMP=1.38
EPS=.012
LR=.00265
STEPS=3
REPULSE=.76
IMITATE=.31
AMP=24.
SCALE=12.
def ask(task,k,note=''):
    return ABOUT[task]+' '+ROLE_MSG[k]+(' '+note if note else '')+' '+PROMPT
def diagnosis(task,program,stats,last):
    pre='Previous validation: '+last if last else 'First attempt.'
    return (ABOUT[task]+' Current priority = '+program[0]+'; margin = '+program[1]+
            f'. Cost relative to reference {stats[0]:.4f}, highest budget fraction {stats[2]:.3f}, '
            f'action rate {stats[5]:.3f}. '+pre+
            ' Which single feature should have a smaller influence when it increases? '
            'Give the feature and a brief testable prediction in one sentence.')
def hint(idea):
    if idea is None:return ''
    return ('Proposed repair: reduce response to '+idea['field']+'. '+idea['raw'].strip())[:230]

class Writer6(OnlineWriter):
    def __init__(self,path):
        super().__init__(path)
        t=self.t
        assert t.cuda.is_available()
        tt=[self.token.encode(' '+x,add_special_tokens=False) for x in VOCAB]
        assert all(len(x)==1 for x in tt)
        self.lex=[x[0] for x in tt]
        self.dictionary=self.net.lm_head.weight[self.lex,:].detach()
        self.info={k:v for k,v in self.info.items() if k not in ('beta','width','top_p','batch','code_limit','idea_limit','diagnosis_batch')}
        self.info.update(lex=self.lex,system=SYS,temperature=TEMP,uniform=EPS,steps=STEPS,lr=LR,
                         amp=AMP,scale=SCALE,beta=REPULSE,imitation=IMITATE,diagnosis_limit=24,diagnosis_temperature=.82,
                         diagnosis_top_p=.93,grammar='two triples and one comparison',probes=PROBES)
        self.info['top_p']=.93

    @lru_cache(256)
    def words(self,task,k,note):
        return self.prompt_ids(ask(task,k,note),ROLE[k]+' =')

    def explain(self,q,seed):
        t=self.t
        prefix='Reduce the influence of'
        token=t.tensor([self.prompt_ids(q,prefix)],device=self.net.device)
        with t.no_grad():
            w=self.net.model(input_ids=token,use_cache=False).last_hidden_state[0,-1]
            logits=t.nn.functional.linear(w,self.dictionary[:8]).float()
            p=t.softmax(logits/1.1,dim=-1).cpu().tolist()
        k=draw(p,random.Random(seed).random())
        self.info['temperature']=.82
        try:
            idea=self.batch([(q,prefix+' '+FIELDS[k]+' because')],24,seed+1)[0]
        finally:self.info['temperature']=TEMP
        return dict(prompt=q,field=FIELDS[k],p=p,seed=seed,**idea)

    def generate(self,task,n,seed,head=None,partners=None,note='',explore=False,
                 amp=AMP,scale=SCALE,show=False,temperature=TEMP,verbose=False):
        # At sampling, rank is produced first; a new margin may condition on that rank.
        # At round time both modules repair the same, already known parent.
        us=uniforms(seed,n*2)
        rows=[]
        for role in (0,1):
            for start in range(0,n,24):
                other=[partners[1-role] if partners else (None if role==0 else rows[i]['code'])
                       for i in range(start,min(n,start+24))]
                batch=[]
                for j,g in enumerate(other):
                    text=note
                    if show and g:text=('Partner '+ROLE[1-role]+' = '+g+'. '+note).strip()
                    batch.append((self.words(task,role,text),role,g,us[n*role+start+j],
                                  .50 if explore and (start+j)>=n//2 else 0.))
                rows.extend(self.sample(batch,head,amp,scale,temperature,verbose))
        audit_rows(rows,seed,n)
        return rows

    def sample(self,batch,head,amp,scale,temperature,verbose):
        t=self.t;device=self.net.device
        B=len(batch);width=max(len(p[0]) for p in batch)
        seq=t.tensor([[self.token.eos_token_id]*(width-len(p[0]))+p[0] for p in batch],device=device)
        mask=t.tensor([[0]*(width-len(p[0]))+[1]*len(p[0]) for p in batch],device=device)
        rows=[dict(role=k,partner=g,p=[],prefix=[],codeshift=[]) for w,k,g,u,e in batch]
        guide=[head.residual(k,g,amp,scale) if head else np.zeros(PROBES) for w,k,g,u,e in batch]
        cache=None
        with t.no_grad():
            for step,pos in enumerate(FREE):
                # Causal KV reuse; include the forced grammar tokens before the next draw.
                loc=mask.cumsum(-1)[:,-seq.shape[1]:]-1
                h=self.net.model(input_ids=seq,attention_mask=mask,position_ids=loc.clamp_min(0),use_cache=True,past_key_values=cache)
                cache=h.past_key_values
                z=t.nn.functional.linear(h.last_hidden_state[:,-1,:],self.dictionary).float()/temperature
                logits=z.cpu().numpy().astype(np.float64)
                new=[]
                for j,(_,k,g,u,e) in enumerate(batch):
                    r=rows[j];q=r['prefix']
                    assert len(q)==pos
                    opts=allowed(q)
                    delta=head.delta(k,q,guide[j]) if head else np.zeros(len(opts))
                    delta=np.clip(delta,-5.,5.)
                    w=logits[j,list(opts)]+delta
                    p=np.exp(w-w.max());p/=p.sum()
                    p=p*(1-EPS)+EPS/len(p)
                    if e:p=p*(1-e)+e/len(p)
                    # Optional protocol 10. All earlier trials use the original probabilities.
                    if head is not None and hasattr(head,'restrict'):
                        p=head.restrict(r,q,p,guide[j])
                    r['p'].append(p.tolist())
                    if verbose:r['codeshift'].append(delta.tolist())
                    pick=opts[draw(p,u[step])]
                    q.append(pick)
                    nxt=[self.lex[pick]]
                    if pos+1 in FIXED:
                        q.append(FIXED[pos+1]);nxt.append(self.lex[FIXED[pos+1]])
                    new.append(nxt)
                seq=t.tensor(new,device=device)
                mask=t.cat((mask,t.ones_like(seq)),1)
        for r in rows:
            r['code']=line(r.pop('prefix'))
            if not verbose:r.pop('codeshift')
        return rows

    def logps(self,task,items):
        # Conditional base policy log likelihood, excluding the learned execution head.
        # Only grammar decisions are supervised. Right padding has no effect on earlier tokens.
        t=self.t
        data=[(self.words(task,k,''),ids(s)) for k,s in items]
        seq=[p+[self.lex[j] for j in x[:-1]] for p,x in data]
        width=max(map(len,seq));dev=self.net.device
        tok=t.tensor([q+[self.token.eos_token_id]*(width-len(q)) for q in seq],device=dev)
        ix=t.tensor([[len(p)-1+j for j in FREE] for p,x in data],device=dev)
        h=self.net.model(input_ids=tok,use_cache=False).last_hidden_state
        z=h[t.arange(len(items),device=dev)[:,None],ix]
        w=t.nn.functional.linear(z,self.dictionary).float()/TEMP
        mask=t.tensor([[[u in allowed(x[:j]) for u in range(len(VOCAB))] for j in FREE] for p,x in data],device=dev)
        goal=t.tensor([[x[j] for j in FREE] for p,x in data],device=dev)
        p=t.softmax(w.masked_fill(~mask,-t.inf),dim=-1).gather(2,goal[:,:,None]).squeeze(-1)
        return (p*(1-EPS)+EPS/mask.sum(-1)).log().sum(-1)

    def update(self,task,rows,lr=LR,steps=STEPS):
        if not rows:return dict(loss=[],norm=[],before=[],after=[],steps=0)
        t=self.t
        unique=list(dict.fromkeys((k,s) for k,g,b in rows for s in (g,b)))
        ix=t.tensor([[unique.index((k,g)),unique.index((k,b))] for k,g,b in rows],device=self.net.device)
        def pair():
            return t.cat([self.logps(task,unique[j:j+20]) for j in range(0,len(unique),20)])[ix]
        params=list(self.adapt.values())
        opt=t.optim.AdamW(params,lr=lr,weight_decay=0.)
        with t.no_grad():initial=pair().detach()
        losses=[];norms=[]
        for i in range(steps):
            opt.zero_grad(set_to_none=True)
            y=pair()
            d=y-initial
            loss=(t.nn.functional.softplus(-REPULSE*(d[:,0]-d[:,1]))-IMITATE*y[:,0]).mean()
            loss.backward()
            norms.append(t.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True).item())
            opt.step()
            losses.append(loss.item())
        opt.zero_grad(set_to_none=True)
        with t.no_grad():post=pair()
        return dict(loss=losses,norm=norms,before=initial.cpu().tolist(),after=post.cpu().tolist(),steps=steps)
