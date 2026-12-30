"""Two independent replay panels. A stable main effect and a crossed effect are different labels."""
from itertools import combinations,product
import numpy as np
from .bench import utility
from .semantic import FIELDS
MARGIN=.0002
NMAIN=4
NCROSS=10
START=('gain - cost if risk > room else gain - risk','value - risk if load > room else gain - cost')
def project(s,left):
    # A syntax-level intervention. Keep the model's condition but transplant
    # the same arithmetic branch into BOTH outcomes. It may fail in replay.
    v=s.split()
    branch=v[:3] if left else v[8:]
    return ' '.join(branch+v[3:8]+branch)
def combine(rows,n,parent,extra=True):
    groups=[]
    for k in range(2):
        proposed=[r['code'] for r in rows[k*n:(k+1)*n]]
        groups.append([parent[k]]+proposed+([project(s,i%2==0) for i,s in enumerate(proposed)] if extra else []))
    return groups

def choose(stats):
    # stats has shape (2,R,C,p). No reference baseline can enter the learning labels as a new program.
    both=(stats[:,:,:,2]<=1.+1e-10).all(axis=0)
    obj=utility(stats).mean(0)
    feasible=both&(obj<obj[0,0]-1e-8)&(stats[...,0].mean(0)<stats[:,0,0,0].mean()-1e-8)
    if not feasible.any():return (0,0)
    w=np.argmin(np.where(feasible,obj,np.inf))
    return tuple(map(int,np.unravel_index(w,obj.shape)))

def labels(stats,digests,grid,margin=MARGIN):
    # A matched reversal is confirmed by re-evaluating the same four cells on panel B.
    cost=utility(stats)
    stable=[];cross=[];plain=[]
    tally=[0,0];nunstable=[0,0];nflat=[0,0]
    for r in (0,1):
        z=cost.swapaxes(1,2) if r else cost
        key=digests.swapaxes(1,2) if r else digests
        rows,cols=grid[r],grid[1-r]
        same=[];pooled=[];rev=[]
        unique=[]
        for ix in range(len(rows)):
            if not any(np.array_equal(key[:,ix],key[:,q]) for q in unique):
                unique.append(ix)
        for i,k in combinations(unique,2):
            if rows[i]==rows[k]:continue
            diff=z[:,k,:]-z[:,i,:]  # positive means row i wins
            seen=set();plus=[];minus=[]
            for j,c in enumerate(cols):
                # Each partner must give a distinct pair of action traces, not just different source code.
                sig=tuple(key[:,[i,k],j].ravel())
                if sig in seen:continue
                seen.add(sig)
                a,b=diff[:,j]
                if min(a,b)>margin:plus.append(j)
                elif max(a,b)<-margin:minus.append(j)
                elif a*b<0:nunstable[r]+=1
                elif a==0 and b==0:nflat[r]+=1
            mean=float(diff.mean())
            if abs(mean)>margin:
                pooled.append((abs(mean),r,i if mean>0 else k,k if mean>0 else i,[],[]))
            for j,l in product(plus,minus):
                # Preferred cells lie on the main diagonal in the stored orientation.
                a,b,c,d=(j,l,i,k) if r else (i,k,j,l)
                gap=min(float(diff[:,j].min()),float(-diff[:,l].max()))
                rev.append((gap,a,b,c,d,r))
            if len(plus)>=2 and not minus:
                score=np.sort(diff[:,plus].min(0))[-2:].mean()
                same.append((float(score),r,i,k,plus,[]))
            if len(minus)>=2 and not plus:
                score=np.sort(-diff[:,minus].max(0))[-2:].mean()
                same.append((float(score),r,k,i,minus,[]))
        tally[r]=len(rev)
        # Lower joint cost against the best available partner AND in the mean.
        # Prefer a difficult alternative in addition to an easy reference negative.
        quality=.65*z.max(axis=0).min(axis=1)+.35*z.mean(axis=(0,2))
        stable.extend(independent(same,NMAIN,quality))
        plain.extend(independent(pooled,NMAIN,z.mean(axis=(0,2))))
        cross.extend(rev)
    selected=[];used=set()
    # Prefer high lower bounds, then keep diverse rectangles before taking more near-duplicates.
    for rep in range(2):
        for z in sorted(cross,key=lambda v:-v[0]):
            _,a,b,c,d,r=z
            tag=(min(a,b),max(a,b),min(c,d),max(c,d))
            if tag in used:continue
            if not rep and any(tag[:2]==w[:2] or tag[2:]==w[2:] for w in used):continue
            selected.append(z);used.add(tag)
            if len(selected)>=NCROSS:break
        if len(selected)>=NCROSS:break
    return dict(stable=stable,pooled=plain,cross=selected,rectangles=tally,disagree=nunstable,ties=nflat)

def independent(items,k,quality):
    order=sorted(items,key=lambda a:(quality[a[2]],quality[a[3]],-a[0]))
    if not order:return []
    out=[]
    for target in dict.fromkeys(z[2] for z in order):
        local=[z for z in order if z[2]==target]
        out.append(local[0])
        if len(local)>1:out.append(local[-1])
        if len(out)>=k:break
    for z in order:
        if len(out)>=k:break
        if z not in out:out.append(z)
    return out[:k]

def examples(grid,e,n='stable'):
    main=[(role,grid[role][a],grid[role][b]) for _,role,a,b,*_ in e[n]]
    cross=[(grid[0][a],grid[0][b],grid[1][c],grid[1][d]) for _,a,b,c,d,_ in e['cross']]
    return main,cross
def review(previous,main):
    # At most one older win for each module, capped at two additional pairs.
    keep=[]
    for k in (0,1):
        for z in reversed(previous):
            if z[0]==k and z not in main:
                keep.append(z);break
    return keep

def panel_stats(panels,grid):
    import hashlib
    results=[];hashes=[]
    pairs=list(product(*grid));s=(len(grid[0]),len(grid[1]))
    for bench in panels:
        raw,behavior=bench.run(pairs)
        results.append(bench.summarize(raw).reshape(*s,-1))
        # One 64-bit digest of all trajectories in this replay panel, preserving order.
        ids=[int.from_bytes(hashlib.blake2b(np.asarray(row,dtype='<u8').tobytes(),digest_size=8).digest(),'little') for row in behavior]
        hashes.append(np.asarray(ids,dtype=np.uint64).reshape(*s,-1))
    return np.stack(results),np.stack(hashes)
def summary(stats,grid,j):
    best=stats[:,j[0],j[1],:].mean(0)
    denied=int((stats[:,:,:,2]>1.+1.e-10).any(0).sum())
    chosen='kept parent' if j==(0,0) else 'changed'
    # Expose a rejected alternative to the next diagnosis. The grid itself stays immutable.
    avg=stats.mean(0)
    bad=np.argmax(avg[...,0]);x,y=map(int,np.unravel_index(bad,avg.shape[:2]))
    return (f'{chosen}, relative cost {best[0]:.3f}; {denied} candidates crossed the limits. '
            f'High-cost example {grid[0][x]} with {grid[1][y]} cost {avg[x,y,0]:.3f}.')
