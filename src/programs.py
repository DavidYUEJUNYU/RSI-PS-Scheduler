"""Numeric interpreter, ridge refits and dispatcher. No execution of generated Python."""
import ast, csv, math, operator, re
from functools import lru_cache
from pathlib import Path
from statistics import mean
import numpy as np
from .sim import simulate,BASE,SCENES
from .forks import FIELDS,TARGETS,alternatives
from .experiment import feasible,idof

OPS={ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,
     ast.Div:lambda x,y:x/y if abs(y)>1e-6 else 0.,
     ast.Lt:operator.lt,ast.Gt:operator.gt,ast.LtE:operator.le,ast.GtE:operator.ge,
     ast.Eq:operator.eq,ast.NotEq:operator.ne}
def bounded(x):
    return min(50.,max(-50.,x))
def clean(text):
    line=text.strip().split('\n',1)[0].split('#',1)[0].strip().strip('`').strip()
    if not line or len(line)>220 or not line.isascii(): raise ValueError('empty or excessive line')
    return line
@lru_cache(None)
def compile_line(line,kind,variables=None):
    if len(line)>220 or not line.isascii():raise ValueError('length')
    names=(('pressure','peak','floor','queue','fast','slow','spread') if kind=='guard'
           else FIELDS+(TARGETS if kind=='score' else ()))
    if variables is not None:
        names=variables
    try:tree=ast.parse(line,mode='eval')
    except (SyntaxError,ValueError):raise ValueError('syntax')
    if sum(1 for _ in ast.walk(tree))>75: raise ValueError('large tree')
    used=set()
    def make(n):
        if isinstance(n,ast.Name) and n.id in names:
            used.add(n.id)
            return operator.itemgetter(names.index(n.id))
        if isinstance(n,ast.Constant) and type(n.value) in (int,float) and abs(n.value)<=1000:
            return lambda x:float(n.value)
        if isinstance(n,ast.UnaryOp) and type(n.op) in (ast.UAdd,ast.USub):
            f=make(n.operand)
            return f if type(n.op)==ast.UAdd else lambda x:-f(x)
        if isinstance(n,ast.BinOp):
            a,b=make(n.left),make(n.right)
            if type(n.op)==ast.Pow and isinstance(n.right,ast.Constant) and n.right.value in (2,3):
                return lambda x:bounded(a(x)**int(n.right.value))
            if type(n.op) in OPS:
                op=OPS[type(n.op)]
                return lambda x:bounded(op(a(x),b(x)))
        if isinstance(n,ast.Call) and not n.keywords and isinstance(n.func,ast.Name):
            f=n.func.id
            if f=='abs' and len(n.args)==1:
                a=make(n.args[0])
                return lambda x:abs(a(x))
            if f in ('min','max') and 2<=len(n.args)<=4:
                fun=min if f=='min' else max
                args=[make(a) for a in n.args]
                return lambda x:fun(a(x) for a in args)
        if isinstance(n,ast.Compare) and len(n.ops)==1 and type(n.ops[0]) in OPS:
            op=OPS[type(n.ops[0])]
            a,b=make(n.left),make(n.comparators[0])
            return lambda x:float(op(a(x),b(x)))
        if isinstance(n,ast.IfExp):
            a,b,c=make(n.test),make(n.body),make(n.orelse)
            return lambda x:b(x) if a(x) else c(x)
        raise ValueError('forbidden node '+type(n).__name__+((' '+n.id) if isinstance(n,ast.Name) else ''))
    f=make(tree.body)
    if kind=='score' and 'gain' not in used:raise ValueError('score omits gain')
    if not used: raise ValueError('constant')
    return f

def readrows(file):
    with file.open(encoding='utf-8',newline='') as fp:return list(csv.DictReader(fp))

class Estimator:
    def __init__(self,folder):
        self.folder=folder
        self.data={}
    def xy(self,split):
        if split not in self.data:
            rows=readrows(self.folder/'forks'/(split+'.csv'))
            x=[tuple(float(r[k]) for k in FIELDS) for r in rows]
            y=np.asarray([[float(r[k]) for k in TARGETS] for r in rows])
            self.data[split]=x,y
        return self.data[split]
    def matrix(self,features,split):
        X,Y=self.xy(split)
        funcs=[compile_line(s,'basis') for s in features]
        Z=np.array([row+tuple(f(row) for f in funcs) for row in X],dtype=float)
        return Z,Y
    @lru_cache(None)
    def fit(self,features):
        X,Y=self.matrix(features,'fit')
        scale=X.std(0)
        if any(scale<1.e-9): raise ValueError('zero variance')
        mu=X.mean(0)
        A=(X-mu)/scale
        # The intercept is not penalized. Convert to raw feature units for inference.
        beta=np.linalg.solve(A.T@A+np.eye(A.shape[1]),A.T@Y)/scale[:,None]
        return np.row_stack((Y.mean(0)-mu@beta,beta)).round(8).tolist()
    @lru_cache(None)
    def check(self,features,split='probe'):
        X,Y=self.matrix(features,split)
        w=np.array(self.fit(features))
        Z=X@w[1:]+w[0]
        Z[:,1:]=np.maximum(0.,Z[:,1:])
        err=(Z-Y)**2
        k=np.argmax(err.sum(1))
        ex=lambda v:dict(zip(FIELDS,[round(float(z),3) for z in v]))
        return dict(loss=round(float(err.mean()),9),components=[round(float(v),8) for v in err.mean(0)],
                    worst=dict(x=ex(X[k]),pred=Z[k].round(3).tolist(),truth=Y[k].round(3).tolist()))

def policy(features,score):
    return dict(features=list(features),score=score)

def make_router(model,p):
    feats=tuple(p['features'])
    extra=[compile_line(s,'basis') for s in feats]
    w=model.fit(feats)
    fn=compile_line(p['score'],'score')
    if 'guard' in p:
        from collections import deque
        guard=compile_line(p['guard'],'guard')
        short,long=deque(),deque()
    def dispatcher(cards,t,L,g,i,thr):
        if 'guard' in p:
            for history,period in [(short,1000),(long,5000)]:
                while history and history[0]<=t-period:history.popleft()
                history.append(t)
            loads=[c.load for c in cards]
            peak,floor=max(loads),min(loads)
            z=(sum(loads)/64,peak/16,floor/16,sum(len(c.queue) for c in cards)/16,
               len(short)/20,len(long)/100,(peak-floor)/16)
            if guard(z)>=0.5:
                dispatcher.alarms+=1
                return loads.index(floor)
        dest=None
        best=0.
        for a,b,x in alternatives(cards,t,L,g,i,thr):
            if dest is None:dest=a
            u,v,z=w[0]
            for f,(k,l,m) in zip(x+tuple(h(x) for h in extra),w[1:]):
                u+=k*f
                v+=l*f
                z+=m*f
            delay,harm=max(0.,v),max(0.,z)
            anchor=u-2*delay-2*harm
            score=.75*anchor+.25*fn(x+(u,delay,harm))
            if score>best:
                dest=b
                best=score
        return dest if dest is not None else min(range(4),key=lambda j:(cards[j].load,j))
    dispatcher.alarms=0
    return dispatcher

SPLITS=dict(dev=range(3),val=range(10,13),test=range(300,312))
class Judge:
    def __init__(self,model):
        self.model=model
    def run(self,p,scene,seed,audit=None):
        if isinstance(p,dict) and 'score' in p:
            return simulate(BASE,scene,seed,router=make_router(self.model,p),audit=audit)
        return simulate(p,scene,seed,audit=audit)
    def trace(self,p,scene,seed):
        import json
        return self.cached(json.dumps(p,sort_keys=True),scene,seed)
    @lru_cache(None)
    def cached(self,key,scene,seed):
        import json
        return self.run(json.loads(key),scene,seed)
    def assess(self,p,split,scenes=SCENES[:4],mode='main'):
        res=[]
        for sc in scenes:
            xs=[self.trace(p,sc,i) for i in SPLITS[split]]
            bs=[self.trace(BASE,sc,i) for i in SPLITS[split]]
            dif=[100*mean(x['alt'][mode][g]-b['alt'][mode][g] for x,b in zip(xs,bs)) for g in range(4)]
            res.append(dict(scene=sc,e=round(mean(x['e'] for x in xs),6),
                      dv=round(max(dif),7),dt=round(mean(x['tt']-b['tt'] for x,b in zip(xs,bs)),6),
                      group=int(np.argmax(dif))+1,complete=all(x['completed']==x['n'] for x in xs)))
        m=dict(e=mean(x['e'] for x in res),dv=max(x['dv'] for x in res),dt=max(x['dt'] for x in res),
               complete=all(x['complete'] for x in res),scenes=res)
        m['ok']=feasible(m)
        return m
