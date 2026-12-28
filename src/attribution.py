"""Two-module component attribution. No knowledge of GPUs, Qwen, cache or units.

A cell contains one cost and one vector of normalised constraints per episode.
Pairs are training examples; the deployment decision always compares real cells.
"""
from collections import defaultdict
from itertools import combinations
from statistics import mean
from hashlib import sha256

def summarize(rows):
    """Each scene gets one vote. Check each metric and each scene separately."""
    scenes=defaultdict(list)
    for x in rows:scenes[x['scene']].append(x)
    means={k:[mean(col) for col in zip(*(x['limits'] for x in g))]
           for k,g in scenes.items()}
    worst=max((x,k,i) for k,values in means.items() for i,x in enumerate(values))
    value=mean(mean(x['cost'] for x in v) for v in scenes.values())
    sig=sha256('|'.join(x['behavior'] for x in rows).encode()).hexdigest()[:24]
    return dict(cost=round(value,9),risk=round(worst[0],8),scene=worst[1],
                metric=worst[2],sig=sig)

def key(x,limit=1.):
    return max(x['risk']-limit,0.),x['cost']

def compare(a,b):
    ka,kb=key(a),key(b)
    return int(ka<kb)-int(ka>kb)

def contrasts(matrix):
    """Return all within-role candidate pairs, including unusable comparisons."""
    out=[]
    for axis in (0,1):
        ids=sorted(set(k[axis] for k in matrix if k[axis]))
        partners=sorted(set(k[1-axis] for k in matrix))
        for a,b in combinations(ids,2):
            votes=[];sigs=set();duplicate=[]
            for p in partners:
                l,r=((a,p),(b,p)) if not axis else ((p,a),(p,b))
                left,right=matrix[l],matrix[r]
                sig=(left['all']['sig'],right['all']['sig'])
                duplicate.append(sig in sigs)
                sigs.add(sig)
                votes.append([compare(left[k],right[k]) for k in ('all','A','B')])
            def classify(rows):
                signs=set(rows)-{0}
                return ('reversal' if len(signs)>1 else 'tie' if not signs else
                        'one' if sum(x!=0 for x in rows)<2 else 'stable')
            old=classify([v[0] for v in votes])
            unique=[v for v,d in zip(votes,duplicate) if not d]
            simple=classify([v[0] for v in unique])
            active=[x for v in unique for x in v if x]
            both=sum(bool(x and y and z) for x,y,z in unique)
            if len(set(active))>1:rule='reversal'
            elif both<2:rule='insufficient'
            else:rule='stable'
            out.append(dict(axis=axis,a=a,b=b,partners=partners,votes=votes,duplicate=duplicate,
                            pooled=old,distinct=simple,robust=rule,support=both,
                            direction=active[0] if rule=='stable' else 0))
    return out

def preferences(matrix,pairs,arm):
    if arm=='fixed':return []
    if arm=='whole':
        candidates=[k for k in matrix if min(k)>0]
        if not candidates:return []
        order=lambda k:key(matrix[k]['all'])
        lo,hi=min(candidates,key=order),max(candidates,key=order)
        if order(lo)==order(hi):return []
        return [(j,a,b) for j,(a,b) in enumerate(zip(lo,hi)) if a!=b]
    if arm not in ('paired','pooled','distinct'):raise ValueError(arm)
    out=[]
    for axis in (0,1):
        eligible=[]
        for p in pairs:
            if p['axis']!=axis:continue
            rule='robust' if arm=='paired' else arm
            if p[rule]!='stable':continue
            signs=[v[0] for v,d in zip(p['votes'],p['duplicate']) if v[0] and (rule=='pooled' or not d)]
            d=p['direction'] if rule=='robust' else signs[0]
            n=p['support'] if rule=='robust' else len(signs)
            a,b=p['a'],p['b']
            eligible.append((n,(axis,a,b) if d>0 else (axis,b,a)))
        if eligible:out.append(max(eligible,key=lambda v:v[0])[1])
    return out

def select(matrix):
    """Selection is identical for all generators, including the frozen one."""
    best=min(matrix,key=lambda cell:key(matrix[cell]['all']))
    stats=matrix[best]['all']
    worst=max((v['all'] for v in matrix.values()),key=key)
    return best,dict(cost=stats['cost'],constraint=stats['risk'],worst_scene=stats['scene'],
        worst_component=stats['metric'],failed=sum(v['all']['risk']>1 for v in matrix.values()),
        max_violation=worst['risk'],failure_scene=worst['scene'],failure_component=worst['metric'])
