"""在原始训练输入和额外复测输入上重跑任一轮。没有语言模型调用，也不改归档。"""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
from contextlib import ExitStack
from pathlib import Path
from itertools import product
import argparse
import numpy as np
from src.six import splits as cfg
from src.six.bench import Panel,utility,domain
from src.six.experiment import check,is_complete
from src.six.io import read,write,arrays
from src.six.evidence import combine,choose,examples,labels,panel_stats,summary
from src.six.diagnostic import split
from src.six.cases import decision
from src.six.replay import identical,checkpoint,gradient
from src.six.semantic import audit_rows
from src.six.accounting import summary as event_summary

def run(root,task,r,n,choice,workers):
    area=cfg.folders(root,task,r)/'online'
    assert is_complete(area)
    doc=read(area/'history.json.gz')
    assert doc['task']==task and doc['seed']==cfg.seed(task,r)
    record=doc['history'][n-1]
    audit_rows(record['rows'],record['code_seed'],doc['n'])
    grid=combine(record['rows'],doc['n'],record['parent'],doc['extra'])
    identical(grid,record['grid'])
    with ExitStack() as st:
        panels=[st.enter_context(Panel(task,xx,workers=workers)) for xx in cfg.ranges(task,r)]
        x,d=panel_stats(panels,grid)
        np.testing.assert_allclose(x,record['stats'],rtol=1e-10,atol=1e-10)
        np.testing.assert_array_equal(d,np.array(record['behavior'],dtype=np.uint64))
    evidence=labels(x,d,grid)
    identical(evidence,record['evidence'])
    selected=choose(x)
    assert list(selected)==record['selected']
    answer=summary(x,grid,selected)
    assert answer==record['summary']
    stable,flips=examples(grid,evidence)
    identical(stable+record['replay'] if stable else [],record['train'])
    identical(flips,record['flip'])
    init=doc['initial_adapter'] if n==1 else doc['history'][n-2]['after']
    new=gradient(record,init,doc['steps'])
    checkpoint(area/f'step{n:02}.npz',record['weights'],new)
    if n<cfg.STEPS:
        after=doc['history'][n]
        assert record['child']==after['parent'] and after['before']==new and answer in after['idea']['prompt']
    print('任务',task,'重复',r,'第',n,'轮')
    print('在两批训练输入重跑全部169项，动作摘要、监督、替换及权重文件均已核对。')
    print('模型提出降低影响的字段',record['idea']['field'],'。该句只是待检验的预测。')
    print('诊断原文片段',record['idea']['raw'].strip())
    print('排序编号 R 和准入编号 G 均从0开始。0 为原程序，1 至 6 为模型生成，7 至 12 为分支折叠。')
    p0=(0,0)
    first=next(z for z in product(range(13),repeat=2) if z!=selected and z!=p0)
    chosen=choice or first
    original=list(dict.fromkeys([p0,selected,first,chosen]))
    def code(pos):
        return (grid[0][pos[0]],grid[1][pos[1]])
    def tag(pos):
        return 'R%d G%d'%pos
    work=split(task,r)
    sample=[code(k) for k in original]
    estimates=[]
    for group in work:
        with Panel(task,group,workers=workers) as p:
            mat,_=p.run(sample)
            estimates.append(p.summarize(mat))
    extra=np.stack(estimates)
    ref=Path(root)/task/'diagnosis_test'/f'r{r:02}.npz'
    if ref.exists():
        expected=arrays(ref)['replay'][n-1]
        for j,pos in enumerate([p0,selected,first]):
            np.testing.assert_allclose(extra[:,original.index(pos)],expected[:,j],atol=1e-10,rtol=1e-10)
    print('两批训练代价及额外两批复测均值均相对同一组输入的默认算法。数值越低越好。')
    reason={'cost':'代价未下降','budget':'场景均值超限','penalty':'加罚后未改善','eligible':'满足条件但未胜出'}
    data={}
    for j,(a,b) in enumerate(original):
        pos=a,b
        c=x[:,a,b]
        label='沿用' if pos==selected==p0 else '采纳' if pos==selected else '父版本' if pos==p0 else reason[decision(x,a,b)]
        data[tag(pos)]=dict(label=label,code=code(pos),training=c[:,0].tolist(),audit=extra[:,j,0].tolist())
        print('%-7s %s  %.6f  %.6f   复测均值 %.6f'%(tag(pos),label,c[0,0],c[1,0],extra[:,j,0].mean()))
        print('  排序',code(pos)[0])
        print('  准入',code(pos)[1])
    proof={}
    if evidence['cross']:
        gap,a,b,g,h,role=evidence['cross'][0]
        print('首组反转。下列数值是含风险惩罚的代价。按行固定排序看准入，按列固定准入看排序。')
        for i,j in product((a,b),(g,h)):
            value=utility(x[:,i,j])
            print('  R%d G%d  %.6f  %.6f   均值 %.6f'%(i,j,value[0],value[1],value.mean()))
            proof[tag((i,j))]=value.tolist()
        print('四次成对比较的最小胜差 %.6f。'%gap)
    print('新稳定偏好',len(stable),'旧例',len(record['replay']),'反转',len(flips))
    print('低秩步数',record['gradient']['steps'],'损失',np.round(record['gradient']['loss'],6))
    print('参数摘要前缀',init[:12],'更新至',new[:12])
    if n<cfg.STEPS:print('确认下一轮继承了实际程序、参数摘要和批次反馈。')
    diff={}
    index=selected if selected!=p0 else chosen
    # First dispatch that actually changes on the original training panels.
    for span in cfg.ranges(task,r):
        if diff:break
        for sc in domain(task).SCENES[:4]:
            if diff:break
            for seed in span:
                d=domain(task)
                prev=d.policy_run(sc,seed,code(p0));cur=d.policy_run(sc,seed,code(index))
                changed=np.flatnonzero(prev[2]!=cur[2])
                if not len(changed):continue
                e=int(changed[0])
                diff=dict(pair=tag(index),scene=sc,seed=seed,index=e,total_changed=int(len(changed)),
                    length=int(len(prev[2])),old_action=int(prev[2][e]),new_action=int(cur[2][e]),
                    old_cost=float(prev[0]),new_cost=float(cur[0]))
                if task=='gpu':
                    inputs=d.input_gpu(sc,seed)
                    diff.update(arrival_ms=float(inputs[0][e]),size=int(inputs[1][e]),group=int(inputs[2][e]))
                    for attr,z in [('old',prev),('new',cur)]:
                        account,cost=event_summary(inputs,z[2])
                        diff[attr]=dict(ttft_ms=float(account[0][e]),stalls=int(account[1][e]),
                           decode_calls=int(account[2].sum()),decode_J=float(account[5]))
                break
    print('按原顺序找到的首个不同动作。编号从0起。整条轨迹变化不能全部归因于这一动作。')
    print(diff if diff else '在训练输入上没有改变动作。')
    return dict(task=task,repeat=r,step=n,source=record['weights'],selected=selected,choices=data,
                counterexample=proof,first_difference=diff,previous=init,current=new)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task',choices=cfg.TASKS,default='gpu')
    p.add_argument('--repeat',type=int,default=0)
    p.add_argument('--round',type=int,default=1)
    p.add_argument('--compare',nargs=2,type=int,metavar=('R','G'))
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--out',type=Path,default=cfg.ROOT/'replay'/'inspection')
    a=p.parse_args()
    if not __debug__:p.error('Keep assertions enabled')
    if a.round not in range(1,cfg.STEPS+1) or a.repeat not in range(cfg.REPS):p.error('round 1..10, repeat 0..15')
    if a.compare and any(x not in range(13) for x in a.compare):p.error('candidate 0..12')
    if a.workers<1:p.error('workers must be positive')
    dst=a.out.resolve()
    if any(x in (cfg.ROOT/'study6',cfg.ROOT/'study5',cfg.ROOT/'src',cfg.ROOT/'data') for x in (dst,*dst.parents)):
        p.error('Choose a directory outside the archive')
    check(dst,'inspection')
    res=run(cfg.ARCHIVE,a.task,a.repeat,a.round,tuple(a.compare or []),a.workers)
    write(dst/f'{a.task}_r{a.repeat:02}_step{a.round:02}.json',res)
if __name__=='__main__':main()
