"""A finite bounded expression grammar, not a menu of policies. Masks generation only."""
from .learner import OnlineWriter, PREFIX, TYPES, K, SYS
from .forks import FIELDS
NAMES=dict(basis=FIELDS, guard=('pressure','peak','floor','queue','fast','slow','spread'))
OPEN={' (':1,' min(':2,' max(':2,' abs(':1}
OPS=(' *',' +',' -',' /')
NUM=(' 0.5',' 1',' 2')
END='<stop>'

class Allowed:
    def __init__(self,kind,tok,names=None):
        self.names=tuple(' '+s for s in (NAMES if names is None else names)[kind])
        keys=self.names+tuple(OPEN)+OPS+NUM+(',',')')
        self.codes={s:tuple(tok.encode(s,add_special_tokens=False)) for s in keys}
        self.codes[END]=(tok.eos_token_id,)
        self.eos=tok.eos_token_id
        for k,t in self.codes.items():
            if not t or any(z!=k and t==c[:len(t)] for z,c in self.codes.items()):
                raise ValueError('ambiguous tokenizer')
    def next(self,prefix):
        if self.eos in prefix:return [self.eos]
        stack=[];seen=set();ops=opens=0
        need=True
        pos=0
        while True:
            if need:
                options=[s for s in self.names if len(seen)>=2 or s not in seen]
                if len(seen)>=2:options.extend(NUM)
                if opens<2:options.extend(OPEN)
            else:
                options=list(OPS) if ops<4 else []
                if stack:options.append(')' if stack[-1]==1 else ',')
                elif len(seen)>=2:options.append(END)
            rem=tuple(prefix[pos:])
            allowed=set()
            for s in options:
                ids=self.codes[s]
                if len(rem)<len(ids) and ids[:len(rem)]==rem:allowed.add(ids[len(rem)])
                if rem[:len(ids)]==ids:break
            else:
                if not allowed:raise ValueError('invalid prefix')
                return sorted(allowed)
            pos+=len(ids)
            if s in OPEN:stack.append(OPEN[s]);opens+=1
            elif s in OPS:need=True;ops+=1
            elif s==',':stack[-1]-=1;need=True
            elif s==')':stack.pop()
            else:
                need=False
                if s in self.names:seen.add(s)

class GrammarWriter(OnlineWriter):
    def __init__(self,path,names=None):
        super().__init__(path)
        self.info['grammar']='two_observations_4ops_2calls_v1'
        self.grammar={k:Allowed(k,self.token,names) for k in TYPES}
    def code(self,queries,seed):
        from transformers import LogitsProcessorList
        tok=self.token
        t=self.t
        kinds=[k for k in TYPES for _ in range(K)]
        def prompt(k):
            chat=[{'role':'system','content':SYS},{'role':'user','content':queries[k]}]
            return tok.apply_chat_template(chat,tokenize=False,add_generation_prompt=True)+PREFIX[k]
        ids=tok([prompt(k) for k in kinds],padding=True,return_tensors='pt').to(self.net.device)
        width=ids['input_ids'].shape[1]
        def mask(input_ids,scores):
            out=t.full_like(scores,-float('inf'))
            for i,row in enumerate(input_ids[:,width:].tolist()):
                allow=self.grammar[kinds[i]].next(row)
                out[i,allow]=scores[i,allow]
            return out
        t.manual_seed(seed)
        with t.inference_mode():
            out=self.net.generate(**ids,do_sample=True,temperature=self.info['temperature'],top_p=self.info['top_p'],
                       max_new_tokens=48,eos_token_id=tok.eos_token_id,pad_token_id=tok.eos_token_id,
                       logits_processor=LogitsProcessorList([mask]))
        xs=[]
        for row in out[:,width:].tolist():
            row=row[:row.index(tok.eos_token_id)]
            xs.append(dict(raw=tok.decode(row,skip_special_tokens=True),tokens=row))
        return dict(basis=xs[:K],guard=xs[K:])
