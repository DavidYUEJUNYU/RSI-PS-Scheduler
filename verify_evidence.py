"""Check the published counts, intervention outcomes and independent raw trajectory aggregates."""
from collections import Counter,defaultdict
from math import isclose
from statistics import mean
from src.credit import ROOT, STEPS, ARMS, REPS, load, checked_adapter, readrows
from src.experiment import feasible

def check(condition, key):
    if not condition:raise ValueError(str(key))

def verify_decisions():
    rounds=[];updated=0;train=0
    for d in ('credit','credit_syntax'):
        folder=ROOT/d
        for a in ARMS:
            for r in range(REPS):
                h=None
                for t in range(1,STEPS+1):
                    x=load(folder/'rounds'/f'{a}_{r}_{t}.json')
                    check(not h or h==x['before'],'model link')
                    check(x['arm']==a and x['step']==t and x['rep']==r,'round name')
                    check(sum(w.size for w in checked_adapter(folder,x['before']).values())==38912,'parameter count')
                    h=x['after']
                    updated+=int(h!=x['before'])
                    train+=len(x['preference'])
                    if h!=x['before']:
                        check(a!='fixed' and x['training']['grad_norm'][0]>0,'unexpected update')
                        checked_adapter(folder,h)
                    rounds.append(x)
    check(len(rounds)==90 and train==32 and updated==25,'experiment counts')
    print('PASS 90 rounds, 25 nonzero updates, 32 preference pairs')
    f=load(ROOT/'diagnosis'/'results.json')
    for cond,n,changed,winners,w,l,t in [('swap',90,375,35,12,20,58),('off',34,47,2,0,2,32)]:
        ds=[v for v in f['details'] if v['condition']==cond]
        check(len(ds)==n and sum(v['changed'] for v in ds)==changed,cond)
        check(sum(v['original']!=v['control'] for v in ds)==winners,cond)
        count=Counter(v['outcome'] for v in ds)
        check((count['original'],count['control'],count['tie'])==(w,l,t),cond)
        print('PASS',cond,'changed / winners',changed,winners,'original / control / tie',w,l,t)
    p=[x for x in f['support'] if x['arm']=='cross']
    check(len(p)==16 and min(x['different_partners'] for x in p)>=2,'duplicate-only support')
    print('PASS 16 crossed pairs have at least two textually different supporting partners')

def verify_traces(folder,ids,n):
    data=readrows(folder/'test.csv')
    a=load(folder/'summary.json')
    check(len(data)==n and set(int(x['seed']) for x in data)==set(ids),folder)
    base={(v['scene'],v['seed']):v for v in data if v['method']=='base'}
    check(len(base)==len(ids)*6,'reference coverage')
    raw=defaultdict(dict)
    for v in data:
        slot=(v['scene'],v['seed'])
        ref=base[slot]
        check(v['n']==ref['n'],'pairing')
        if 'completed' in v:check(v['completed']==v['n'],'incomplete batch')
        key=(v['method'],int(v['rep']))
        check(slot not in raw[key],('duplicate',slot))
        raw[key][slot]=v
    def close(i,j):
        return isclose(i,j,rel_tol=1e-8,abs_tol=1.1e-6)
    for (name,r),v in raw.items():
        check(set(v)==set(base),('missing slot',name,r))
        m=a[name]['runs'][r]
        dt=[];dv=[];energy=[];bad=0
        for sc in ('low','mid','high','burst'):
            slots=[(sc,str(i)) for i in ids]
            def delta(idx,k):return float(v[idx][k])-float(base[idx][k])
            energy.append(mean(float(v[i]['e']) for i in slots))
            dt.append(mean(delta(i,'tt') for i in slots))
            dv.extend(mean(delta(i,k) for i in slots) for k in ('risk1','risk2','risk3','risk4'))
            bad+=sum(not feasible(dict(dv=max(delta(i,k) for k in ('risk1','risk2','risk3','risk4')),
                       dt=delta(i,'tt'),complete=True)) for i in slots)
        check(close(mean(energy),m['e']) and close(max(dt),m['dt']) and close(max(dv),m['dv']),(name,r))
        check(m['ok']==(round(max(dt),6)<=50 and round(max(dv),7)<=.5) and m['bad']==bad,(name,r))
    print('PASS',n,'test rows',len(ids),'shared seeds,',len(raw),'version slots',folder.name)
    return data,a

def main():
    verify_decisions()
    d=ROOT/'recovery'
    verify_traces(ROOT/'credit_results',range(800,820),4080)
    verify_traces(d,range(1000,1040),8400)
    data,a=verify_traces(d/'calibrated',range(1200,1260),20160)
    def main_rows(k):return [v for v in data if v['method']==k and v['scene'] in ('low','mid','high','burst')]
    def pooled(k):
        rows=main_rows(k)
        return sum(float(x['e'])*int(x['n']) for x in rows)/sum(int(x['n']) for x in rows)
    base=pooled('base');actual=pooled('cal_cross3')
    check(sum(int(x['n']) for x in main_rows('base'))==113158,'request count')
    print('Pooled J/1000 and savings %',round(base,3),round(actual,3),round(100*(1-actual/base),3))
    vals=[v for v in main_rows('cal_cross3') if v['ok']=='False']
    check(len(vals)==12 and all(v['scene']=='burst' and float(v['dt'])>50 for v in vals),'tail incidents')
    print('PASS 12 threshold violations out of 720 trajectories')
    for k in ('base','old_rsi','feedback','cal_fixed3','cal_whole3','cal_plain3','cal_cross3'):
        v=a[k]
        print(k,'J/1000',round(v['e'],3),'pass',v['ok'],'of',v['n'],'saving %',round(100*(1-v['e']/a['base']['e']),3))
    print('PASS all evidence checks')

if __name__=='__main__':main()
