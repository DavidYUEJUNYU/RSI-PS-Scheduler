"""Export fully sourced, paired comparisons from archived JSON. Standard library only."""
from pathlib import Path
import argparse,csv,math,json
ROOT=Path(__file__).resolve().parent
DB=ROOT/'study6'
NAMES={'gpu':'显卡调度','cache':'缓存替换','pack':'在线装箱'}
SCALE='代价降幅百分比'
SCORE='得分增量百分点'


def data(path):
    return json.loads((DB/path).read_text(encoding='utf-8'))


def make():
    main='analysis/results.json'
    src=data(main)
    lines=[]
    def add(task,kind,method,control,entry,source,pointer,scope,unit=SCALE,primary=False):
        if isinstance(entry,dict):
            v=entry['effect']
            lower,upper=entry['ci']
            n=entry['n']
        else:
            v,lower,upper=entry
            n=16
        assert n==16 and all(math.isfinite(x) for x in (lower,v,upper)) and lower<=upper
        triplet=[task,kind,method,control,unit]
        lines.append([*triplet,*[f'{x:.6f}' for x in (v,lower,upper)],n,
                      '六项主检验' if primary else '补充比较',scope,'study6/'+source,pointer])
    for key,x in NAMES.items():
        t=src[key]
        for label,k,method,control in (
            ('全体直接提案','direct','完整生成器','冻结生成器'),
            ('仅带权重','raw_lora','低秩增量','冻结生成器'),
            ('直接生成','vs_offline','逐轮更新','等样本离线更新'),
            ('直接生成','vs_plain','逐轮更新','按搭档均值学习'),
            ('直接生成','vs_nodiag','完整上下文','移除诊断上下文'),
            ('直接生成','vs_shuffle','保留搭档关系','打乱搭档'),
            ('四选一','budget_4_frozen','完整生成器','冻结生成器'),
            ('十二选一','picked','完整生成器','冻结生成器'),
            ('十轮档案','search_frozen','完整训练','冻结模型读历史'),
            ('部署代价','vs_base','完整方法',{'gpu':'最小负载','cache':'最近最少使用','pack':'最紧适配'}[key])):
            if k not in t['contrast']:continue
            note='四场景等权。16次训练各32套全部计入，64个确认种子。' if k not in ('picked','budget_4_frozen','search_frozen','vs_base') else '四场景等权。封存部署后评分，256个确认种子。'
            add(x,label,method,control,t['contrast'][k],main,key+'.contrast.'+k,note,
                primary=key!='pack' and k in ('direct','picked'))
        for k,control in [('vs_expert','强化手工'),('vs_v5','原第五版'),('vs_v5mod','第五版配新执行器')]:
            if k not in t['contrast'] or key=='pack':continue
            add(x,'十二选一部署', '完整方法',control,t['contrast'][k],main,key+'.contrast.'+k,
                '主确认集四场景等权。手工保护随执行器配置变化。')
        add(x,'未见反转','完整交互','打乱搭档',t['mechanism']['score']['comparisons']['shuffle'],
            main,key+'.mechanism.score.comparisons.shuffle','三张独立网格。仅衡量优势变化的方向，不表示两次都选对。',SCORE,key!='pack')
        for cat,method,control,k in (
                ('challenger','完整生成器','全程无语言模型','full_vs_adaptive_direct'),
                ('composition','联合改写','相同引导但未限制行为','joint_vs_direct'),
                ('composition','联合改写','同等行为约束的冻结模型','joint_vs_frozen_joint'),
                ('composition','联合改写','沿用原程序','joint_vs_anchor'),
                ('distillation','联合集合蒸馏','原低秩增量','joint_vs_initial'),
                ('distillation','联合集合蒸馏','模仿在用程序','joint_vs_copy'),
                ('rollout','每步刷新前缀','固定前缀','refresh_vs_static'),
                ('rollout','计入未来代价','仅刷新前缀','future_vs_refresh'),
                ('rollout','刷新并计未来代价','固定前缀','future_vs_static'),
                ('rollout','计入未来代价','沿用原程序','future_vs_anchor'),
                ('rollout','计入未来代价','无追加训练','future_vs_initial'),
                ('rollout','计入未来代价','模仿在用程序','future_vs_copy')):
            q=cat+'/results.json'
            col='contrasts' if cat=='challenger' else 'contrast'
            p=data(q)[key]
            label,detail={'challenger':('无模型对照','另取64个确认种子，保留完整预算。'),
                'composition':('行为保持','增加训练状态记忆。未在测试负载上选程序。'),
                'distillation':('集合蒸馏','追加24步训练，移除执行时行为约束。'),
                'rollout':('前缀学习','从第十轮权重另加24步，包含全部64份提案。')}[cat]
            add(x,label,method,control,p[col][k],q,key+'.'+col+'.'+k,detail)
            if cat=='rollout' and k in ('refresh_vs_static','future_vs_refresh','future_vs_static'):
                add(x,'旧选择全部保留',method,control,p['change_pp'][k]['retain'],q,
                    key+'.change_pp.'+k+'.retain','每对程序在全部历史状态上与原程序一致才通过。',SCORE)
        for phase,scope in [('main','四种主场景'),('stress','两种压力场景')]:
            q='first_error/results.json'
            v=data(q)[key]['held'][phase]['novel_reduction_pp']
            add(x,scope+'新状态组合冲突下降','联合改写','分别改写',v,q,
                key+'.held.'+phase+'.novel_reduction_pp',
                '以全部状态比较为分母。每个决策固定初态，两项单改保持原选择但合用改变计为冲突。','冲突下降百分点')
    for name,reference in [('base','最小负载'),('v5','原第五版')]:
        d=src['gpu']['hardware']['online_12']
        for code,kind in [('energy_','三种负载等权能耗'),('pooled_','按量能耗'),('time_','每千词元用时')]:
            add('单卡回放',kind,'第六版部署',reference,d[code+name],main,
                'gpu.hardware.online_12.'+code+name,'48块，三负载等权或按实际输出量汇总。单卡执行，无空闲段。')
    for name,reference in [('base','最小负载'),('primary_online_12','同批第六版主程序'),('ledger_frozen_12','同保护冻结模型'),('ledger_expert','同保护强化手工')]:
        k='ledger_online_12_vs_'+name
        z=data('prefix/results.json')['comparisons'][k]
        add('显卡调度','逐前缀保护','第六版配逐次保护',reference,z['energy'],'prefix/results.json',
            'comparisons.'+k+'.energy','独立256个输入，程序保持原校准选择。保护由人工设计。')
    assert sum(r[9]=='六项主检验' for r in lines)==6
    # Resolve every exported cell again from its pointer. No inferred values.
    db={}
    for r in lines:
        if r[11] not in db:db[r[11]]=data(r[11][7:])
        rec=db[r[11]]
        for c in r[12].split('.'):rec=rec[c]
        v=[rec['effect'],*rec['ci']] if isinstance(rec,dict) else rec
        assert r[5:8]==[f'{n:.6f}' for n in v]
    return lines


def target_rows(src):
    """Seven pre-declared engineering thresholds. These are not seven null hypotheses."""
    g,c=src['gpu'],src['cache']
    assert g['scene_names'][3]=='burst'
    main=g['metrics']['online_12']
    assert main['n']==16*256
    assert g['contrast']['vs_base']['effect']==main['saving']
    assert c['contrast']['vs_base']['effect']==c['metrics']['online_12']['saving']
    result=[]
    def row(what,ref,inequality,target,metric,key,comment):
        if isinstance(metric,dict):
            lo,hi=metric['ci']
            value=metric['effect']
            limits=[f'{v:.6f}' for v in (lo,hi)]
            assert metric['n']==16
        else:
            limits=['','']
            value=metric
        assert math.isfinite(value) and inequality in ('至少','至多')
        margin=(1 if inequality=='至少' else -1)*(value-target)
        result.append([what,ref,inequality,f'{target:.2f}',f'{value:.6f}',f'{margin:.6f}',
                       '达到' if margin>=0 else '未达到',*limits,comment,key])
    row('显卡四场景同权节能','最小负载','至少',23,g['contrast']['vs_base'],'gpu.contrast.vs_base',
        '四场景标定仿真。先求每千词元能耗的均值，后取相对降幅。')
    row('显卡按量节能','最小负载','至少',12,main['pooled'],'gpu.metrics.online_12.pooled',
        '同批四场景按输出量汇总。此表不另列区间。')
    row('突发轨迹超限率','相对最小负载的容差','至多',.5,100.*main['counts'][3]/main['n'],
        'gpu.metrics.online_12.counts[3] 与 n',f"突发超限 {main['counts'][3]} 次，共 {main['n']} 次。相同输入跨训练重复复用。高载另有 {main['counts'][2]} 次超限。")
    row('缓存部署降本','最近最少使用','至少',10,c['contrast']['vs_base'],'cache.contrast.vs_base',
        '双方共享缓存负载。采用校准选出的程序。')
    for title,q,name,value in (('显卡',g,'gpu',15),('缓存',c,'cache',6)):
        row(title+'直接生成降本','冻结生成器','至少',value,q['contrast']['direct'],name+'.contrast.direct',
            '每个重复直接生成32套，全部计入。保留动作响应模型，清空历史文字。')
    row('显卡十二选一降本','冻结生成器同预算','至少',2,g['contrast']['picked'],'gpu.contrast.picked',
        '双方各用前十二套校准后部署。按点估计判定，区间下界并未达到目标。')
    assert len(result)==7
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT/'replay'/'evidence.csv')
    p.add_argument('--verify',action='store_true')
    a=p.parse_args()
    if not __debug__:p.error('Checks require assertions')
    rows=make()
    out=a.out.resolve()
    if a.verify and (out.parent==DB or DB in out.parents):p.error('Use separate output')
    if out.suffix!='.csv':p.error('Choose a CSV file')
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('w',encoding='utf-8-sig',newline='') as f:
        c=csv.writer(f,lineterminator='\n')
        c.writerow(['任务','估计对象','方法','参照','单位','配对估计','区间下界','区间上界','训练重复数','证据类型','范围与限制','来源','字段路径'])
        c.writerows(rows)
    if a.verify:
        assert out.read_text(encoding='utf-8-sig')==(DB/'evidence.csv').read_text(encoding='utf-8-sig')
    goals=target_rows(data('analysis/results.json'))
    path=out.with_name(out.stem+'_targets.csv')
    if a.verify and path.parent==DB:p.error('Choose a separate output directory')
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        c=csv.writer(f,lineterminator='\n')
        c.writerow(['工程目标','参照','方向','目标百分比','实得百分比','达标余量百分点','按点估计判定',
                    '配对区间下界','配对区间上界','限定条件','主分析字段'])
        c.writerows(goals)
    if a.verify:
        assert path.read_text(encoding='utf-8-sig')==(DB/'evidence_targets.csv').read_text(encoding='utf-8-sig')
    print('Engineering goals by point estimate',sum(r[6]=='达到' for r in goals),'of',len(goals))
    print('Verified',len(rows),'sourced paired estimates including six primary comparisons.')


if __name__=='__main__':main()
