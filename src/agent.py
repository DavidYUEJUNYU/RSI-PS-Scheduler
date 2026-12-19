"""Native local model adapter. No API keys or executable model output."""
from .sim import GRID
import math
import random
import json

REV = '989aa7980e4cf806f80c7fef2b1adb7bc71aa306'
MODEL = 'Qwen/Qwen2.5-1.5B-Instruct'
TEMP=1.2
MENU={k:(v[1:] if k=='cap' else v) for k,v in GRID.items()}
ARMS=['random','blind','rsi','fixed_focus']
def feedback(parent,summary,history):
    # Automatic selection of an evidence window. No final test information here.
    focus=parent['focus']
    key={'energy':'e','risk':'dv','delay':'dt'}[focus]
    example=max(summary['scenes'],key=lambda x:x[key])
    return dict(parent=parent,mean_J_per_1000=summary['e'],max_extra_pp=summary['dv'],
                max_ttft_increase_ms=summary['dt'],diagnosis=focus,worst=example,
                last_rounds=history[-2:])
def prompt(fb):
    desc=' '.join(f"{k} is "+' '.join(f"{chr(65+i)}={x}" for i,x in enumerate(v))+'.' for k,v in MENU.items())
    return ('Improve this GPU dispatch rule. Minimize J per 1000 tokens while keeping every class extra '
            'late-gap rate dv <= 0.50 percentage points, extra P95 first-token delay dt <= 50 ms. '
            'Base policy cap=1 always balances. You may pack a new request into a busy server below cap if '
            'prompt tokens <= length and predicted share of current clients affected <= risk percent. '
            'Otherwise balance. Higher cap and length can save energy at low load but may cause stalls. '
            'rank pack prioritizes the fullest, safe the fewest affected, short the shortest context. '
            'focus selects the next diagnostic case. Try a different tradeoff if a candidate failed. '
            'Feedback fields e=energy, dv=extra risk, dt=extra delay, busy=mean active GPUs, peak=longest gap and '
            'request id, time and affected groups. History ordered old to new.\n'
            +json.dumps(fb,separators=(',',':'))+'\n'+desc+
            '\nOutput one option letter per field, in order cap, length, risk, rank, focus.')
def dist(logits):
    scores=[math.exp((x-max(logits))/TEMP) for x in logits]
    return [x/sum(scores) for x in scores]
def select(probs,u):
    t=0
    for i,p in enumerate(probs):
        t+=p
        if u<t:return i
    return len(probs)-1

def uniforms(seed):
    rnd=random.Random(seed)
    return [[rnd.random() for _ in MENU] for _ in range(2)]
def parse(logits,seed,arm):
    """Reconstruct all discrete choices from the stored logits and PRNG seed."""
    proposals=[]
    for xs,uu in zip(logits,uniforms(seed)):
        d={}
        for (k,v),l,u in zip(MENU.items(),xs,uu):
            if len(l)!=len(v) or not all(math.isfinite(y) for y in l):
                raise ValueError('Invalid score vector')
            d[k]=v[select(dist(l),u)]
        if arm=='fixed_focus':d['focus']='energy'
        proposals.append(d)
    return proposals

class LocalAgent:
    def __init__(self,path):
        import os
        os.environ['TRANSFORMERS_OFFLINE']='1'
        import torch,transformers
        self.torch=torch
        self.tok=transformers.AutoTokenizer.from_pretrained(path,local_files_only=True)
        device='cuda' if torch.cuda.is_available() else 'cpu'
        self.model=transformers.AutoModelForCausalLM.from_pretrained(path,
                 torch_dtype=torch.float16 if device=='cuda' else torch.float32,
                 attn_implementation='sdpa',local_files_only=True).to(device).eval()
        self.info=dict(model=MODEL,revision=REV,temperature=TEMP,
                       transformers=transformers.__version__,torch=str(torch.__version__),
                       device=torch.cuda.get_device_name() if device=='cuda' else 'cpu',
                       dtype=str(self.model.dtype),sampler='five constrained next tokens',paid_api_calls=0)
        self.ids=[]
        for i in range(7):
            ids=self.tok.encode(chr(65+i),add_special_tokens=False)
            assert len(ids)==1
            self.ids+=ids
    def logits(self,query,seed):
        torch=self.torch
        with torch.inference_mode():
            seq=self.tok.apply_chat_template([{'role':'user','content':query}],add_generation_prompt=True,tokenize=True)
            prefix=[seq.copy(),seq.copy()]
            scores=[[],[]]
            coins=uniforms(seed)
            for pos,(k,items) in enumerate(MENU.items()):
                for x in prefix:x.extend(self.tok.encode(k+'=',add_special_tokens=False))
                tokens=torch.tensor(prefix,dtype=torch.long,device=self.model.device)
                logits=self.model(tokens,use_cache=False,logits_to_keep=1).logits[:,-1,self.ids[:len(items)]].float().cpu().tolist()
                for j,q in enumerate(logits):
                    scores[j].append(q)
                    letter=select(dist(q),coins[j][pos])
                    prefix[j].extend([self.ids[letter],*self.tok.encode('\n',add_special_tokens=False)])
        return scores
