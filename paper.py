"""Camera-ready v2 plots and table cells. Run from the repository root."""
import argparse, shutil, csv, json
from pathlib import Path
from statistics import mean
import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager,pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch,Rectangle
import numpy as np
from src.sim import ROOT,SCENES
from src.experiment import load,dump
from src.programs import readrows

def arg():
    p=argparse.ArgumentParser()
    p.add_argument('--source',type=Path,default=ROOT/'evolution')
    p.add_argument('--out',type=Path,default=ROOT/'replay'/'v2'/'figures')
    return p.parse_args()
a=arg()
out=a.out
out.mkdir(exist_ok=True,parents=True)
d=a.source/'results'
data=load(d/'summary.json')
traces=readrows(d/'test.csv')
rounds=readrows(d/'rounds.csv')
repair=readrows(a.source/'repair'/'scores.csv')
prediction=readrows(d/'prediction.csv')
fonts={x.name for x in font_manager.fontManager.ttflist}
fname=next((n for n in ['SimHei','Microsoft YaHei','Noto Sans CJK SC','Source Han Sans SC','WenQuanYi Zen Hei','PingFang SC'] if n in fonts),None)
if fname is None:raise RuntimeError('Install SimHei or Noto Sans CJK SC')
plt.rcParams.update({'font.family':[fname,'DejaVu Sans'],'font.size':10.5,'axes.unicode_minus':False,
 'axes.linewidth':.75,'axes.spines.top':False,'axes.spines.right':False,'lines.linewidth':1.6,
 'legend.frameon':False,'pdf.fonttype':42,'xtick.labelsize':9.5,'ytick.labelsize':9.5,'axes.labelpad':3})
blue,green,orange,red,ink,purple='#1461A7','#008778','#D47318','#BC3846','#183757','#65499E'
series=[blue,green,orange]
def save(fig,i):
    for ext in ('png','pdf'):fig.savefig(out/f'fig{i}.{ext}',facecolor='white',dpi=340,metadata={'Creator':'RSI PS Scheduler'})
    plt.close(fig)
def prep(ax):
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#D2DEE9',linestyle='--',lw=.6)
    ax.spines[['bottom','left']].set_color('#8193A9')
    ax.tick_params(length=2.4)
for i in (1,2,3):
    for ext in ('pdf','png'):
        f='fig'+str(i)+'.'+ext
        shutil.copyfile(ROOT/'figures'/f,out/f)

fig=plt.figure(figsize=(7.2,3.58))
ax=fig.add_axes([0,0,1,1],xlim=(0,720),ylim=(0,358))
ax.axis('off')
def box(x,y,w,h,col,bg,title,rows):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.3,rounding_size=8',lw=1.2,ec=col,fc=bg))
    ax.text(x+w/2,y+h-16,title,ha='center',va='center',color=col,size=11.3,weight='bold')
    for k,tx in enumerate(rows):ax.text(x+w/2,y+h-37-17*k,tx,ha='center',va='center',color=ink,size=9.6)
def arrow(pts,c=ink,dash=False):
    if len(pts)>2:
        x,y=zip(*pts[:-1]);ax.plot(x,y,lw=1.4,ls='--' if dash else '-',color=c)
    ax.add_patch(FancyArrowPatch(pts[-2],pts[-1],mutation_scale=12,color=c,lw=1.4,arrowstyle='-|>',linestyle='--' if dash else '-'))
box(10,249,191,84,blue,'#EDF5FF','同一到达状态',['参考卡与候选卡','复制当前队列与批次'])
box(262,249,191,84,blue,'#EDF5FF','成对排空',['只更改一次请求去向','记录能量与延迟差'])
box(514,249,195,84,green,'#E6F7F2','代价模型',['追加特征并拟合三项代价','筛选集决定是否保留'])
arrow([(202,291),(261,291)],blue);arrow([(454,291),(513,291)],blue)
box(10,117,191,84,purple,'#F4EEFF','本地语言模型',['读取残差与执行记录','诊断问题并编写代码'])
box(262,117,191,84,purple,'#F4EEFF','受限解释器',['特征表达式与评分函数','检查变量和运算范围'])
box(514,117,195,84,orange,'#FFF4DF','完整轨迹仿真',['先检查四档风险与等待','再比较每千词元能耗'])
arrow([(202,159),(261,159)],purple);arrow([(454,159),(513,159)],purple)
arrow([(425,202),(425,225),(550,225),(550,248)],purple)
ax.text(488,234,'候选特征',size=9,ha='center',va='center',color=purple)
arrow([(657,248),(657,202)],green)
ax.text(649,223,'代价预测',size=9,ha='right',va='center',color=green)
ax.text(484,171,'评分',size=9,ha='center',color=purple)
arrow([(550,116),(550,91),(104,91),(104,116)],red,True)
ax.text(330,104,'下一轮读取模型误差、程序和拒绝原因',ha='center',va='center',color=red,size=9.7)
box(10,7,699,60,ink,'#F0F5FA','独立检验',['验证集选择快照      新负载检验     突发失效诊断     独立修复与再次冻结'])
arrow([(661,116),(661,68)],ink)
save(fig,4)

fig,axs=plt.subplots(1,2,figsize=(7.2,3.42))
fig.subplots_adjust(left=.088,bottom=.15,top=.75,right=.975,wspace=.29)
start=float(next(r['probe'] for r in prediction if r['arm']=='anchor'))
for k,c in enumerate(series):
    rows=[x for x in rounds if x['arm']=='feedback' and int(x['rep'])==k]
    for ax,col,initial,scale in zip(axs,('probe','dev_e'),(start,load(a.source/'rounds'/'feedback_0_1.json')['dev']['e']),(1000,1)):
        ax.plot(range(6),[initial*scale]+[float(z[col])*scale for z in rows],marker='o^s'[k],ls=['-','--','-.'][k],color=c,label='重复'+str(k+1),ms=5)
for ax,t in zip(axs,['筛选集均方误差乘以千','开发集每千词元能耗  焦耳']):
    prep(ax);ax.set_xticks(range(6));ax.set_xlabel('迭代轮次');ax.set_title(t,size=10.7,pad=7,color=ink)
fig.legend(*axs[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.52,1.022),ncol=3,fontsize=10)
save(fig,5)

fig,ax=plt.subplots(figsize=(7.2,2.94))
fig.subplots_adjust(left=.108,right=.99,bottom=.13,top=.83)
prep(ax)
for rep,c in enumerate(series):
    u=[mean(float(x['dt']) for x in traces if x['load']==s and int(x['rep'])==rep and x['arm']=='feedback') for s in SCENES[:4]]
    bars=ax.bar(np.arange(4)+.235*(rep-1),u,width=.214,label='重复'+str(rep+1),color=c)
    ax.bar_label(bars,fmt='%.1f',padding=2,fontsize=9)
ax.axhline(50,ls='--',lw=1.4,color=red,label='50毫秒上限')
ax.axhline(0,lw=.8,color=ink)
ax.set_xticks(range(4),['低负载','中负载','高负载','突发负载'])
ax.set_ylabel('首词元尾延迟增量  毫秒',size=10);ax.set_ylim(-19,94)
ax.legend(loc='lower center',bbox_to_anchor=(.5,.99),ncol=4,fontsize=9.8)
save(fig,6)

fig,ax=plt.subplots(figsize=(7.2,2.98))
fig.subplots_adjust(left=.106,right=.99,bottom=.187,top=.83)
prep(ax)
seeds=list(range(300,312))
for rep,c in enumerate(series):
    u=[float(x['dt']) for x in traces if x['load']=='burst' and int(x['rep'])==rep and x['arm']=='feedback']
    ax.scatter(np.asarray(seeds)+.19*(rep-1),u,label='重复'+str(rep+1),marker='o^s'[rep],s=32,color=c)
ax.axhline(50,color=red,lw=1.3,ls='--',label='50毫秒上限')
ax.set_xticks(seeds)
ax.set_ylabel('单轨迹增量  毫秒')
ax.set_ylim(-80,420)
ax.set_xlabel('突发负载随机种子')
ax.legend(loc='lower center',bbox_to_anchor=(.5,.99),ncol=4,fontsize=9.8)
save(fig,7)

fig,axs=plt.subplots(1,2,figsize=(7.2,4.02))
fig.subplots_adjust(left=.11,right=.974,bottom=.13,top=.78,wspace=.32)
for ax,field,ttl,bounds in zip(axs,('delay_ms','e'),('最大等待增量  毫秒','每千词元能耗  焦耳'),((-6,120),(1320,1900))):
    prep(ax)
    for j,(name,arm,c) in enumerate([('原程序','feedback',blue),('人工','hand',purple),('独立修复','fresh',orange),('递归修复','repair',green)]):
        v=[float(x[field]) for x in repair if x['arm']==arm]
        ax.scatter(np.arange(3)+.145*(j-1.5),v,marker='o^sD'[j],color=c,s=40,label=name)
    ax.set_xticks(range(3),['重复1','重复2','重复3'])
    ax.set_title(ttl,color=ink,fontsize=11,pad=7)
    ax.set_ylim(*bounds)
    ax.set_xlim(-.47,2.47)
axs[0].axhline(50,ls='--',lw=1.2,color=red)
fig.legend(*axs[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.53,1.012),ncol=4,fontsize=10,columnspacing=1.6)
save(fig,8)
table5=[['调度方法','千词元能耗','等待增量','风险增量','达标版本']]
for k,t in [('base','最小负载'),('old_rsi','旧版规则'),('anchor','基础回归'),('quadratic','二阶回归'),('grid','权重网格'),('independent','独立生成'),('inherit','仅继承'),('feedback','完整反馈')]:
    x=data[k]
    table5.append([t,('*' if k=='quadratic' else '')+format(x['e'],'.2f'),format(x['worst_dt'],'.2f'),format(x['worst_dv'],'.3f'),str(x['ok'])+'份'])
table6=[['冻结后处理','预测误差','千词元能耗','最大等待增量','达标次数']]
for k,t in [('no_feature','移除新特征'),('no_score','恢复原评分'),('feedback','完整反馈')]:
    v=mean(float(x['audit']) for x in prediction if x['arm']==k and x['stage']=='route')
    x=data[k]
    table6.append([t,format(v,'.5f'),('*' if k=='feedback' else '')+format(x['e'],'.2f'),format(x['worst_dt'],'.2f'),str(x['ok'])+'次'])
dump(out/'tables.json',dict(t5=[[3.4,3.35,3.0,2.75,3.1],table5],t6=[[3.5,2.65,3.35,3.6,2.5],table6]))
