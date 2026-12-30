"""离线复算已知失败输入。它不计入后续独立的256个新种子。"""
import argparse
from pathlib import Path
import numpy as np
from src.six import gpu,latency,accounting
from src.six.experiment import check,is_complete
from src.six.request import RULES,SEEDS
from src.six.io import arrays,read,write
from src.six import splits as cfg

def inspect(out,r):
    check(out,'failure_replay')
    sc='low';seed=58127
    data=gpu.input_gpu(sc,seed);n=len(data[0])
    program=latency.pool(cfg.ARCHIVE)['online_12'][r]
    cols=np.eye(4,dtype=np.int64)[data[2]].cumsum(0)
    shadow=gpu.base6(sc,seed)
    ref=gpu.reference_times(data,shadow,'main',ledger=True)
    ref_count=ref[n:].reshape(n,4).astype('int64')
    ref_limit=ref_count+(cols*127)//200
    vault=cfg.ROOT/'study6/request/test'
    assert is_complete(vault)
    book=read(vault/'book.json.gz')
    j=book['index']['joint_online_12'][r]
    orig=arrays(vault/'low.npz')['cost'][j,SEEDS.index(seed)]
    result=dict(repetition=r,seed=seed,scenario=sc,program=program,requests=n,fast=int(cols[-1,0]),
              allowance=int(ref_limit[-1,0]-ref_count[-1,0]),baseline=int(ref_count[-1,0]),variants={})
    for label,choice in [('wait_and_stall',RULES['joint']),('prefix',np.r_[latency.locked(),50.,1.,1.])]:
        E,q,seq,v,_=gpu.policy_run(sc,seed,program,4,choice)
        if label=='wait_and_stall':np.testing.assert_allclose(orig[:6],np.r_[E,q],atol=1.e-7)
        charged=np.zeros((n,4),np.int64)
        t=accounting.replay(*data,seq,gpu.LIMITS,charged)
        np.testing.assert_array_equal(v[:,5:9],charged)
        running=charged.cumsum(0)
        over=np.flatnonzero(running[:,0]>ref_limit[:,0])
        z=dict(final=int(running[-1,0]),delta_pp=float(100.*(q[1]-shadow[1][1])),extra_ms=float((t[0]-ref[:n]).max()),
               violations=over.tolist(),assignments=seq.tolist(),charges=running[:,0].tolist(),cost=E)
        result['variants'][label]=z
        print(label,'尾部累计停顿',z['final'],'相对参照增加 %.6f 个百分点'%z['delta_pp'],
              '最快组暂超预算的前缀个数',len(z['violations']))
    result['limits']=ref_limit[:,0].tolist()
    result['shadow']=ref_count[:,0].tolist()
    result['arrivals']=data[0].tolist()
    result['changes']=np.flatnonzero(np.array(result['variants']['wait_and_stall']['assignments'])!=seq).tolist()
    print('组内人数',result['fast'],'原有停顿',result['baseline'],'最多允许新增',result['allowance'])
    print('两种算法的改派差异，编号从0开始',result['changes'])
    print('这个已知反例只用于解释原因。对新输入的验证见 study6/prefix/results.json。')
    write(out/f'known_r{r:02}.json',result)
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repeat',type=int,choices=range(cfg.REPS),default=2)
    p.add_argument('--out',type=Path,default=cfg.ROOT/'replay/case')
    a=p.parse_args()
    assert __debug__
    if any(x in (cfg.ROOT/'study6',cfg.ROOT/'study5',cfg.ROOT/'src',cfg.ROOT/'data') for x in (a.out.resolve(),*a.out.resolve().parents)):p.error('Choose a directory outside the archive')
    inspect(a.out,a.repeat)
