"""Two short Python expressions -> checked arithmetic stack. No eval or generated imports."""
import ast
import math
import numpy as np
from functools import lru_cache
from numba import njit
FIELDS=('gain','value','cost','risk','room','load','past','loss')
LIM=60
# -8..8 constants in eighths, plus 2 and 4. Arithmetic is bounded.
CONST=(0.,.125,.25,.375,.5,.625,.75,.875,1.,1.5,2.,3.,4.)
OPS={ast.Add:32,ast.Sub:33,ast.Mult:34,ast.Div:35,ast.Lt:36,ast.Gt:37,ast.LtE:38,ast.GtE:39,ast.Eq:40,ast.NotEq:41}
CALL={'max':42,'min':43,'abs':44}
@lru_cache(20000)
def parse(text):
    if not isinstance(text,str) or len(text)>420 or '\n' in text:raise ValueError('length')
    ops=[]
    def visit(n,d=0):
        if d>11:raise ValueError('depth')
        def one(x):visit(x,d+1)
        if type(n) is ast.Name and n.id in FIELDS:ops.append(1+FIELDS.index(n.id))
        elif type(n) is ast.Constant and type(n.value) in (int,float) and n.value in CONST:
            ops.append(10+CONST.index(n.value))
        elif type(n) is ast.BinOp and type(n.op) in OPS:
            one(n.left);one(n.right);ops.append(OPS[type(n.op)])
        elif type(n) is ast.Compare and len(n.ops)==1 and type(n.ops[0]) in OPS:
            one(n.left);one(n.comparators[0]);ops.append(OPS[type(n.ops[0])])
        elif type(n) is ast.Call and type(n.func) is ast.Name and n.func.id in CALL and not n.keywords and len(n.args)==(1 if n.func.id=='abs' else 2):
            for v in n.args:one(v)
            ops.append(CALL[n.func.id])
        elif type(n) is ast.UnaryOp and type(n.op) is ast.USub:
            one(n.operand);ops.append(45)
        elif type(n) is ast.IfExp:
            one(n.test);one(n.body);one(n.orelse);ops.append(46)
        else:raise ValueError('operation')
    visit(ast.parse(text.strip(),mode='eval').body)
    if not 0<len(ops)<LIM:raise ValueError('size')
    return tuple(ops)
@lru_cache(30000)
def code(text):
    o=parse(text)
    z=np.zeros(LIM,dtype=np.int32);z[:len(o)]=o
    return z

def compile_pair(p):
    if not isinstance(p,(tuple,list)) or len(p)!=2:raise ValueError(p)
    return np.stack([code(x) for x in p])

@njit(cache=True)
def score(pr,vals,stack):
    n=0
    for op in pr:
        if op==0:break
        if op<32:
            v=vals[op-1] if op<10 else CONST[op-10]
        elif op>=44:
            if op==46:
                n-=3
                v=stack[n+1] if stack[n] else stack[n+2]
            else:
                n-=1
                v=abs(stack[n]) if op==44 else -stack[n]
        else:
            n-=2
            a,b=stack[n],stack[n+1]
            if op==32:v=a+b
            elif op==33:v=a-b
            elif op==34:v=a*b
            elif op==35:v=a/b if abs(b)>=1e-5 else 0.
            elif op==36:v=(1. if a<b else 0.)
            elif op==37:v=(1. if a>b else 0.)
            elif op==38:v=(1. if a<=b else 0.)
            elif op==39:v=(1. if a>=b else 0.)
            elif op==40:v=(1. if a==b else 0.)
            elif op==41:v=(1. if a!=b else 0.)
            elif op==42:v=max(a,b)
            else:v=min(a,b)
        stack[n]=min(1.e6,max(-1.e6,v))
        n+=1
    return stack[0]
