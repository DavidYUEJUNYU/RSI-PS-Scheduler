"""Standard-library verification of the archived study, including recomputation of key endpoints.
No packages, GPU, model, downloads or execution of model-authored Python are needed.
"""
import argparse,ast,array,math,sys,statistics,struct,zipfile,hashlib,gzip,json,itertools,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent/'study6'
RUN=ROOT/'run'
def j(f):
    with (gzip.open(f,'rt',encoding='utf-8') if f.suffix=='.gz' else f.open(encoding='utf-8')) as g:
        return json.load(g)
def digest(f):
    h=hashlib.sha256()
    with f.open('rb') as g:
        for b in iter(lambda:g.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def hashcheck(path):
    s=j(path)
    assert s
    for key,w in s.items():
        item=path.parent/key
        assert item.resolve().is_relative_to(path.parent.resolve()) and digest(item)==w,(path,key)
    return len(s)
def data(f,name):
    # Minimal reader limited to small C-order little-endian 64-bit arrays.
    with zipfile.ZipFile(f) as container,container.open(name+'.npy') as g:
        assert g.read(6)==b'\x93NUMPY'
        version,minor=g.read(2)
        assert version in (1,2)
        n=(struct.unpack('<H',g.read(2)) if version==1 else struct.unpack('<I',g.read(4)))[0]
        assert 0<n<8192
        header=ast.literal_eval(g.read(n).decode('ascii'))
        assert header['fortran_order'] is False
        shape=header['shape']
        assert len(shape)<7 and math.prod(shape)<8_000_000
        typ={'<f8':'d','<i8':'q','<i4':'i','|b1':'B'}[header['descr']]
        v=array.array(typ)
        v.frombytes(g.read())
        if sys.byteorder!='little':v.byteswap()
        assert len(v)==math.prod(shape)
        return v,shape
avg=statistics.fmean
def check(x,y):
    assert math.isclose(x,y,abs_tol=2e-9,rel_tol=2e-9),(x,y)
def ratio(x,y):
    return 100*(1.-avg(x)/avg(y))
def objective(row):
    return row[0]+.12*row[3]+(.12+.025*min(10.,row[2]-1.) if row[2]>1.+1e-10 else 0.)
def online(root):
    d=j(root/'history.json.gz')
    assert d['arm']=='online' and len(d['history'])==10
    parent=d['start'];before=d['initial_adapter']
    accepted=0;crosses=0;steps=0
    for index,h in enumerate(d['history']):
        assert parent==h['parent'] and h['before']==before and h['step']==index+1
        n=d['n']
        left,right=h['grid']
        assert parent==[left[0],right[0]]
        assert left[1:1+n]+right[1:1+n]==[q['code'] for q in h['rows']]
        assert len(left)==len(right)==13 and len(h['stats'])==2
        def value(i,k):
            z=[s[i][k] for s in h['stats']]
            return avg(map(objective,z)),max(row[2] for row in z),avg(row[0] for row in z)
        origin,_,physical=value(0,0)
        options=[]
        for i,k in itertools.product(range(13),repeat=2):
            score,risk,cost=value(i,k)
            if risk<=1.+1e-10 and score<origin-1.e-8 and cost<physical-1.e-8:
                options.append((score,i,k))
        _,i,k=min(options) if options else (origin,0,0)
        assert h['selected']==[i,k]
        parent=[left[i],right[k]]
        assert h['child']==parent
        accepted+=bool(i or k)
        for margin,a,b,c,e,role in h['evidence']['cross']:
            assert a!=b and c!=e and role in (0,1)
            for s in h['stats']:
                # If rank is varied the two column-wise inequalities must hold.
                # If the gate is varied the same is true along each row.
                delta=[objective(s[b][c])-objective(s[a][c]),objective(s[a][e])-objective(s[b][e])]
                if role:delta=[objective(s[a][e])-objective(s[a][c]),objective(s[b][c])-objective(s[b][e])]
                assert min(delta)>.0002 and min(delta)>=margin-1.e-10
            crosses+=1
        assert bool(h['train'])==(h['after']!=before)
        before=h['after'];steps+=h['gradient']['steps']
        assert digest(root/f'step{index+1:02}.npz')==h['weights']
    assert parent==d['deploy'] and before==d['final_adapter']
    return accepted,crosses,steps
def fixed(root,book,out):
    refs=book['picked']
    need={a[k] for a in refs for k in ('online_12','base','frozen_12')}
    scores={};pooled={}
    for f in sorted((root/'test').glob('deployment_*.npz')):
        ids,_=data(f,'ids')
        if not need.intersection(ids):continue
        raw,(n,sc,s,col)=data(f,'raw')
        assert n==len(ids) and sc==6 and s==256 and col==15
        for k,i in enumerate(ids):
            if i not in need:continue
            pos=k*sc*s*col
            costs=raw[pos:pos+4*s*col:col]
            counts=raw[pos+6:pos+4*s*col:col]
            assert min(costs)>0 and min(counts)>0
            scores[i]=avg(costs)
            pooled[i]=sum(a*b for a,b in zip(costs,counts))
    series=lambda k:[scores[q[k]] for q in refs]
    base,fit,cold=map(series,['base','online_12','frozen_12'])
    saving=ratio(fit,base)
    pooled_saving=ratio([pooled[q['online_12']] for q in refs],[pooled[q['base']] for q in refs])
    chosen=ratio(fit,cold)
    if out:
        check(saving,out['metrics']['online_12']['saving'])
        check(pooled_saving,out['metrics']['online_12']['pooled'])
        check(chosen,out['contrast']['picked']['effect'])
    return saving,pooled_saving,chosen
def direct(root,book,out):
    refs=book['direct']
    need={v for q in refs for k in ('online','frozen') for v in q[k]}
    scores={}
    for f in sorted((root/'test').glob('direct_*.npz')):
        ids,_=data(f,'ids')
        if not need.intersection(ids):continue
        raw,(n,s,col)=data(f,'seed_cost')
        assert n==len(ids) and s==64 and col==3
        for k,i in enumerate(ids):
            if i in need:scores[i]=avg(raw[k*s*col:(k+1)*s*col:col])
    series=lambda k:[avg(scores[v] for v in q[k]) for q in refs]
    delta=ratio(series('online'),series('frozen'))
    if out:check(delta,out['contrast']['direct']['effect'])
    return delta
def condition(root,out):
    recalls=[[],[]];cases=0
    for i in range(3):
        for role in (0,1):
            f=root/'rectangles'/('block%d.npz'%i)
            row,(r,h,k)=data(f,'value'+str(role))
            _,(n,_)=data(f,'pairs'+str(role));cases+=n
            assert r==16 and h==10 and k==4 and n>0
            for method,x in enumerate(recalls):
                x.extend(row[method*k::h*k])
    a,b=map(avg,recalls)
    if out:
        check(a,out['mechanism']['score']['detail']['both']['avg'][0])
        check(b,out['mechanism']['score']['detail']['shuffle']['avg'][0])
        assert cases==out['mechanism']['count']
    return 100*a,100*b,cases
def physical(root,out):
    plan=j(root/'hardware_plan'/'plan.json.gz')
    assert len(plan['tasks'])==48
    full={k:[] for k in ('base','v5','online_12')}
    for task in plan['tasks']:
        for k in full:
            rec=j(root/'hardware'/('block%02d'%task['k'])/(k+'.json.gz'))
            s=rec['power']['data']
            assert rec['tokens']==128*task['n'] and len(s)>1
            E=sum((b[2]+a[2])*(b[0]-a[0])*.5 for a,b in zip(s,s[1:]))
            check(E,rec['power']['integral_J'])
            full[k].append(1000.*E/rec['tokens'])
    savings=ratio(full['online_12'],full['base'])
    if out and 'hardware' in out:check(savings,out['hardware']['online_12']['energy_base']['effect'])
    return savings
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--tasks',nargs='+',default=['gpu','cache','pack'],choices=['gpu','cache','pack'])
    p.add_argument('--training-only',action='store_true')
    a=p.parse_args()
    if not __debug__:raise RuntimeError('Do not disable assertions')
    tick=time.perf_counter()
    report={} if a.training_only else j(ROOT/'analysis'/'results.json')
    for t in a.tasks:
        domain=RUN/t
        hashes=sum(hashcheck(f) for f in domain.rglob('complete.json'))
        runs=[online(domain/('r%02d'%r)/'online') for r in range(16)]
        accepted,flips,steps=map(sum,zip(*runs))
        print(f'{t}: files hashed {hashes}, changes {accepted}/160, stable reversals {flips}, optimizer steps {steps}',flush=True)
        if a.training_only:continue
        ref=report[t]
        assert ref['training']['loop']['online']['accept']==accepted
        assert ref['training']['loop']['online']['cross']==flips
        path=domain/'validation'/'book.json.gz'
        assert digest(path)==j(domain/'test'/'source.json')['book_hash']
        book=j(path)
        assert len(book['direct'])==len(book['picked'])==16
        save,pooled,picked=fixed(domain,book,ref)
        raw=direct(domain,book,ref)
        agree,shuffle,count=condition(domain,ref)
        print(f'  system vs default {save:.4f}%, pooled {pooled:.4f}%')
        print(f'  vs frozen: direct {raw:.4f}%, calibrated {picked:.4f}%')
        print(f'  crossover directions on {count} witnesses: {agree:.4f}% vs shuffled {shuffle:.4f}%')
        if t=='gpu':print(f'  single-board replay vs default {physical(domain,ref):.4f}%')
    print('PASS archived numerical and integrity checks. No model or simulator was run.',round(time.perf_counter()-tick,2),'s')
if __name__=='__main__':main()
