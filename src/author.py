"""Local code proposals and the observable feedback provided to the author."""
import os, platform, json
from .agent import MODEL,REV
from .forks import FIELDS

START='gain - 2 * delay - 2 * harm'
SYS="""You design Python scheduling algorithms. Follow the user's output format. Do not use Markdown."""
TASK="""A new request normally goes to the least loaded GPU. Your code scores moving it to each busy alternative. Use the largest positive score, else keep the original GPU. Minimize energy under hard delay and risk limits.
Observed variables for basis or score:
idle = 1 if the reference GPU is idle, else 0
fill = alternative load / 16
floor = reference load / 16
life = remaining fraction of the longest running job
size = input tokens / 1024
late = count of users exposed to a stall / 4
wait = extra wait / 50 ms
pressure = cluster load / 64
A ridge model learns three predictions on paired simulations. Add ONE feature to reduce its errors; combine two or more observations by multiplication or a nonlinear function. Do not repeat existing features.
Predictions for score ONLY: gain = energy saved / 600 J (higher better), delay = extra first-token delay / 50 ms, harm = extra missed gaps / 4 (lower better). The score MUST use gain. A conservative score subtracts costs. You write a challenger, blended with a fixed conservative anchor (25% challenger). Avoid overloading busy servers. Keep both formulas short."""
def ask(state):
    return TASK+'\n'+state+'\nDiagnose the main failure and suggest a specific change in ONE short sentence.'
def code_prompt(q,idea,kind):
    desc = ('a new nonlinear feature for regression. Use at least two observations. Do NOT use gain, delay or harm.'
            if kind=='basis' else 'a new dispatch score. Use gain as benefit and penalize risks. Do not use basis.')
    names=', '.join(FIELDS) + (', gain, delay, harm' if kind=='score' else '')
    return q.rsplit('\n',1)[0]+'\nDesign idea: '+idea+'\nComplete ONE short line of Python code: '+desc+'\nUse only '+names+'. Allowed: + - * / decimal constants, abs, min, max, parentheses and inline if-else. No other variables or functions. End with a newline.'

class Writer:
    def __init__(self,path):
        os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
        import torch, transformers
        self.t=torch
        self.token=transformers.AutoTokenizer.from_pretrained(path,local_files_only=True,padding_side='left')
        device='cuda' if torch.cuda.is_available() else 'cpu'
        self.net=transformers.AutoModelForCausalLM.from_pretrained(path,torch_dtype=torch.float16 if device=='cuda' else torch.float32,attn_implementation='sdpa',local_files_only=True).to(device).eval()
        self.info=dict(model=MODEL,revision=REV,python=platform.python_version(),transformers=transformers.__version__,
                       torch=str(torch.__version__),device=torch.cuda.get_device_name() if device=='cuda' else device,
                       dtype=str(self.net.dtype),temperature=0.82,top_p=0.93,batch=2,idea_limit=42,code_limit=48)
        self.ends=[self.token.eos_token_id]+[i for i in range(len(self.token)) if '\n' in self.token.decode([i])]
    def batch(self,requests,limit,seed):
        t=self.t
        def fmt(q,prefix):
            chat=[{'role':'system','content':SYS},{'role':'user','content':q}]
            return self.token.apply_chat_template(chat,tokenize=False,add_generation_prompt=True)+prefix
        ids=self.token([fmt(*x) for x in requests],padding=True,return_tensors='pt').to(self.net.device)
        t.manual_seed(seed)
        with t.inference_mode():
            out=self.net.generate(**ids,do_sample=True,temperature=self.info['temperature'],top_p=self.info['top_p'],
                        max_new_tokens=limit,eos_token_id=self.ends,pad_token_id=self.token.eos_token_id)
        lines=[]
        for row in out[:,ids['input_ids'].shape[1]:].tolist():
            if self.token.eos_token_id in row: row=row[:row.index(self.token.eos_token_id)]
            lines.append(dict(raw=self.token.decode(row,skip_special_tokens=True),tokens=row))
        return lines
    def write(self,q,seed):
        ideas=self.batch([(q,'Diagnosis:')]*2,42,seed)
        calls=[(code_prompt(q,i['raw'].strip(),k),k+' =') for i in ideas for k in ('basis','score')]
        code=self.batch(calls,48,seed+1)
        return [dict(idea=i,basis=code[2*j],score=code[2*j+1]) for j,i in enumerate(ideas)]
