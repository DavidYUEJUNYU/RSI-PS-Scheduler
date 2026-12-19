"""Rebuild eight black-and-white figures from the supplied calibration and experiment logs."""
from pathlib import Path
import argparse,csv,json
import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager as fm, pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from matplotlib.ticker import MaxNLocator, FuncFormatter
import numpy as np
from src.sim import PS,ROOT
fonts={f.name for f in fm.fontManager.ttflist}
f=next((n for n in ('SimHei','Noto Sans CJK SC','Microsoft YaHei','Source Han Sans SC','WenQuanYi Zen Hei','PingFang SC') if n in fonts),None)
if f is None:raise SystemExit('Install SimHei or Noto Sans CJK SC first.')
plt.rcParams.update({'font.family':[f,'DejaVu Sans'],'font.size':10,'axes.unicode_minus':False,
 'axes.linewidth':.75,'axes.spines.top':False,'axes.spines.right':False,'lines.linewidth':1.4,
 'legend.frameon':False,'pdf.fonttype':42,'axes.labelcolor':'black','text.color':'black',
 'ytick.labelsize':9,'xtick.labelsize':9,'savefig.dpi':340})
pa=argparse.ArgumentParser()
pa.add_argument('--input',type=Path,default=ROOT)
pa.add_argument('--output',type=Path,default=ROOT/'figures')
pa.add_argument('--concepts',action='store_true')
a=pa.parse_args()
a.output.mkdir(parents=True,exist_ok=True)
def save(i):
    fig=plt.gcf()
    for ext in ('png','pdf'):
        fig.savefig(a.output/f'fig{i}.{ext}',facecolor='white',metadata={'Creator':'RSI scheduler'})
    plt.close(fig)
def canvas(h):
    fig=plt.figure(figsize=(6.02,h))
    ax=fig.add_axes([0,0,1,1])
    ax.set(xlim=(0,100),ylim=(0,100))
    ax.axis('off')
    return ax
def box(x,y,w,h,label,fill='.97',size=10,weight='normal',lw=.8):
    ax.add_patch(Rectangle((x,y),w,h,fc=fill,ec='black',lw=lw))
    ax.text(x+w/2,y+h/2,label,ha='center',va='center',fontsize=size,linespacing=1.32,weight=weight)
def arrow(*pts,dashed=False):
    x,y=zip(*pts)
    if len(pts)>2:ax.plot(x[:-1],y[:-1],color='.15',lw=.83,ls='--' if dashed else '-')
    ax.add_patch(FancyArrowPatch(pts[-2],pts[-1],arrowstyle='-|>',mutation_scale=9,lw=.85,
                                 color='.1',linestyle='--' if dashed else '-',shrinkA=0,shrinkB=.6))
def label(x,y,s,sz=9):ax.text(x,y,s,ha='center',va='center',fontsize=sz)
ax=canvas(2.12)
for i,(t,u) in enumerate([('当前框架','策略与记忆'),('执行任务','记录运行轨迹'),('外部评价','计算目标差距'),('生成修改','提出候选规则')]):
    x=1+i*26
    box(x,62,20,31,t+'\n'+u,fill=('.9' if i==0 else '.98'),size=9.6)
    if i:arrow((x-6,77.5),(x,77.5))
box(79,9,20,29,'复测候选\n核验约束',fill='.90')
box(42,9,25,29,'接受有效修改\n或保留原版本')
box(1,9,25,29,'更新框架\n写入尝试记录',fill='.90')
arrow((89,62),(89,38));arrow((79,23.5),(67,23.5));arrow((42,23.5),(26,23.5));arrow((11,38),(11,62))
label(19,50,'下一轮')
arrow((79,15),(73,15),(73,2),(21,2),(21,9),dashed=True)
label(50,50,'拒绝记录也进入后续记忆')
save(1)
ax=canvas(2.14)
for x,t in [(11,'持久状态'),(46,'更新依据'),(84,'检验重点')]:label(x,91,t,10.3)
for i,(x,y,z) in enumerate([('模型参数','自生成样本与奖励','跨样本能力变化'),('外部记忆','任务结果与失败描述','后续检索是否有效'),('运行框架','程序执行与版本比较','新规则是否被继承')]):
    h=59-i*28
    box(1,h,20,22,x,'.9');box(29,h,34,22,y);box(71,h,28,22,z)
    arrow((21,h+11),(29,h+11));arrow((63,h+11),(71,h+11))
save(2)
def figbase(h=2.42,b=.22,t=.82,l=.12,r=.97):
    f,ax=plt.subplots(figsize=(6.02,h));f.subplots_adjust(left=l,right=r,top=t,bottom=b)
    ax.grid(axis='y',color='.86',ls=':',lw=.8);ax.set_axisbelow(True)
    return ax
def vector(k):return np.array([float(row[k]) for row in PS])
x=vector('ref_tbt_ms');y=vector('jnd_ms')
ax=figbase(2.45,.235,.82)
ax.errorbar(x,y,yerr=[y-vector('jnd_ci_lo'),vector('jnd_ci_hi')-y],fmt='ko',ms=4,elinewidth=.9,capsize=3,label='实测阈值与区间')
ax.plot(x,np.polyval(np.polyfit(x,y,1),x),'k--',lw=1.1,label='线性拟合')
ax.plot(x,vector('jnd_order_controlled_ms'),ls=':',marker='s',ms=4,mfc='white',color='k',label='顺序校正')
ax.set(xticks=x,xticklabels=['25.00','41.67','61.11','77.78'],xlabel='参考字符间隔（毫秒）',ylabel='辨别阈值（毫秒）',ylim=(2,17),xlim=(20,83),yticks=[4,8,12,16])
ax.legend(loc='lower center',bbox_to_anchor=(.5,1.0),ncol=3,fontsize=8.6)
save(3)
ax=canvas(2.21)
for y,lab in [(70,'请求执行'),(40,'规则改进'),(10,'独立检验')]:
    label(8,y+10.5,lab,9.7)
    ax.plot([.3,99],[y-4]*2,lw=.55,color='.65')
for i,labels in enumerate([('到达与档位','四实例分发','计时与计能'),('候选与记忆','本地语言模型','开发反馈'),('冻结版本','独立回放','配对比较')]):
    y=70-30*i
    for j,t in enumerate(labels):
        x=18+29*j;box(x,y,22,21,t,'.9' if j==1 else '.98')
        if j:
            s=((x-7,y+10.5),(x,y+10.5));arrow(*(s[::-1] if i==1 else s))
arrow((87,70),(87,61));arrow((29,40),(29,31));arrow((29,61),(29,65.5),(58,65.5),(58,70))
save(4)
if a.concepts:raise SystemExit
r=a.input/'results'
def data(n):return json.loads((r/(n+'.json')).read_text(encoding='utf8'))
with (r/'trials.csv').open() as f:track=list(csv.DictReader(f))
summary=data('summary')
methods=['rr','base','fixed','random','blind','rsi','fixed_focus','uniform']
names=['轮询','最小负载','固定感知','随机搜索','独立提案','递归改进','固定案例','统一阈值']
ax=figbase(2.39,.21,.82,.135,.968)
for rep,(mk,ls) in enumerate(zip('os^',['-','--',':'])):
    t=[z for z in track if z['method']=='rsi' and int(z['rep'])==rep]
    ys=[data('initial')['e']]+[float(z['chosen_e']) for z in t[::2]]
    ax.plot(range(6),ys,color='k',marker=mk,mfc='white' if rep else 'k',ms=4.7,ls=ls,label='重复'+str(rep+1))
ax.set(xticks=range(6),xlabel='改进轮次',ylabel='千词元能耗（焦耳）')
ax.legend(ncol=3,loc='lower center',bbox_to_anchor=(.5,.99),fontsize=8.5)
save(5)
ax=figbase(1.94,.21,.77,.15,.98)
xx=np.arange(4)
for j,k in enumerate(['fixed','random','blind','rsi']):
    y=np.array(summary[k]['main']['v'])-summary['base']['main']['v']
    ax.bar(xx+(j-1.5)*.19,y,width=.174,facecolor=['white','.78','.50','.13'][j],edgecolor='k',lw=.7,hatch=['//','','..',''][j],label=names[methods.index(k)])
ax.axhline(0,lw=.8,color='black')
ax.set_xticks(xx,['第一档','第二档','第三档','第四档'])
ax.set_ylabel('风险增量（百分点）',fontsize=8.3)
ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
ax.legend(ncol=4,loc='lower center',bbox_to_anchor=(.5,1),fontsize=8.1,columnspacing=1.1)
save(6)
ax=figbase(2.07,.265,.92,.144,.972)
colors=['.05','.5']
for ok in [0,1]:
    z=[x for x in track if x['method']=='rsi' and (float(x['dt'])<=50 and float(x['dv'])<=.5)==bool(ok)]
    ax.scatter([float(x['dv']) for x in z],[float(x['proposed']) for x in z],
            edgecolors='black',facecolors='white' if not ok else '.10',s=19,marker='o' if ok else '^',linewidths=.8,label='可行' if ok else '越界')
ax.axvline(.5,ls='--',color='k',lw=.9)
ax.set(xlabel='最大分档风险增量（百分点）',ylabel='千词元能耗（焦耳）')
ax.legend(loc='best',fontsize=8.3)
save(7)
ax=figbase(2.42,.195,.82,.117,.985)
xx=np.arange(5)
for i,m in enumerate(['fixed','blind','rsi']):
    yy=[summary[m][s]['vs_base'] for s in ['low','mid','high','burst','shift']]
    a1,lo,hi=np.array(yy).T
    ax.bar(xx+(i-1)*.23,a1,width=.214,color=['white','.67','.12'][i],edgecolor='black',lw=.7,
           yerr=[a1-lo,hi-a1],error_kw=dict(capsize=2,lw=.8,color='k'),label=names[methods.index(m)])
ax.axhline(0,color='black',lw=.8)
ax.set_xticks(xx,['低负载','中负载','高负载','突发负载','构成变化'])
ax.set_ylabel('相对节能率（%）')
ax.legend(ncol=3,loc='lower center',bbox_to_anchor=(.5,1),fontsize=8.7)
save(8)
