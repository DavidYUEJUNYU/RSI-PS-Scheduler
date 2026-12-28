"""Figures and table cells from the archived trials. Run in the repository root."""
import argparse, shutil
import numpy as np

import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager,pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch,Rectangle
from src.experiment import load,dump
from src.sim import ROOT


p=argparse.ArgumentParser()
p.add_argument('--out',type=type(ROOT),default=ROOT/'replay'/'v5'/'figures')
p.add_argument('--study',type=type(ROOT),default=ROOT/'study5')
p.add_argument('--partial',action='store_true')
a=p.parse_args()
partial=a.partial
out=a.out
out.mkdir(exist_ok=True,parents=True)
fonts={x.name for x in font_manager.fontManager.ttflist}
fname=next((n for n in ['SimHei','Microsoft YaHei','Noto Sans CJK SC','Source Han Sans SC','WenQuanYi Zen Hei','PingFang SC'] if n in fonts),None)
if fname is None:raise RuntimeError('Install SimHei or Noto Sans CJK SC')
plt.rcParams.update({'font.family':[fname,'DejaVu Sans'],'font.size':11,'axes.unicode_minus':False,
 'axes.linewidth':.75,'axes.spines.top':False,'axes.spines.right':False,'lines.linewidth':1.6,
 'legend.frameon':False,'pdf.fonttype':42,'xtick.labelsize':10,'ytick.labelsize':10,'axes.labelpad':3})
blue,green,orange,red,ink,purple='#185E9B','#007D71','#B4530C','#B12E46','#193651','#6445A1'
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
        nm=f'fig{i}.{ext}'
        shutil.copyfile(ROOT/'figures'/nm,out/nm)

s=a.study
tasks=('gpu','cache')
def scene(h):
    f=plt.figure(figsize=(7.2,h/100))
    ax=f.add_axes([0,0,1,1],xlim=(0,720),ylim=(h,0))
    ax.set_axis_off()
    return f,ax
def label(x,y,txt,size=11,color=ink,bold=False,align='center'):
    ax.text(x,y,txt,ha=align,va='center',color=color,fontsize=size,weight='bold' if bold else 'normal')
def area(x,y,w,h,face,edge,radius=7):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size='+str(radius),
                   facecolor=face,edgecolor=edge,linewidth=.85))
def arrow(a,b,col=blue,style='-'):
    ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=12,color=col,lw=1.3,
                                   shrinkA=0,shrinkB=0,linestyle=style))
def rule(x,y,u,v,col=blue):
    ax.plot((x,u),(y,v),color=col,lw=1.2)
f,ax=scene(358)
area(6,8,708,233,'#F6F9FC','#BBCEDF',9)
label(23,30,'共用的自我改进过程',12,blue,True,'left')
label(697,30,'每轮交叉执行二十五种组合',10.7,muted:='#4F6278',False,'right')
cols=[(20,150,'#E1EDFC',blue,'模型写代码','四项观测与运算符','四段排序', '四段放行'),
      (198,148,'#EAEEFC',purple,'交叉执行','固定一段替换另一段','样本甲','样本乙'),
      (374,150,'#DCF3EF',green,'筛选训练偏好','合并相同动作证据','至少两种搭配','两批胜负一致'),
      (552,148,'#FDEBD7',orange,'分开更新','继承获胜程序','按偏好微调模型','复习历史偏好')]
for i,(x,w,face,col,head,sub,a,b) in enumerate(cols):
    area(x,52,w,137,'white',col,6)
    label(x+w/2,73,head,12.7,col,True)
    label(x+w/2,99,sub,10.1)
    if i!=1:
        for y,st in ((114,a),(150,b)):
            area(x+9,y,w-18,28,face,face,3)
            label(x+w/2,y+14,st,10.6)
    else:
        for j in range(2):
            label(x+39+69*j,122,(a,b)[j],9.1,purple)
            for u in range(5):
                for v in range(5):
                    ax.add_patch(Rectangle((x+13+69*j+u*10,134+v*9),8,7,fc=(purple if (v,u)==(2,1) else '#B4C4ED' if u==1 or v==2 else '#E6E9F6'),ec='none'))
    if i<3:arrow((x+w+2,119),(cols[i+1][0]-2,119),ink)
rule(626,190,626,217,green);rule(626,217,537,217,green);rule(184,217,94,217,green);arrow((94,217),(94,190),green)
area(185,204,350,24,'#F6F9FC','#F6F9FC')
label(360,216,'下一轮继承获胜组合、训练后的权重与偏好记录',10.6,green,True)
arrow((210,242),(210,264),purple);arrow((511,242),(511,264),purple)
for x,title,first,second,col,face in [(6,'GPU 调度','候选忙卡的优先级','能耗、等待与感知风险',blue,'#E7F1FC'),
                                        (369,'在线缓存','候选淘汰项的优先级','回源代价与未命中率',green,'#E3F5F1')]:
    area(x,266,345,85,face,col)
    label(x+66,308,title,12.8,col,True);rule(x+129,280,x+129,337,col)
    label(x+236,293,first,11.5);label(x+236,322,second,11)
arrow((351,297),(369,297),blue)
arrow((369,317),(351,317),green)
save(f,4)
# The intervals are from exact finite-population random thinning. They are not CIs.
match=load(s/'probes'/'matching.json')
f=plt.figure(figsize=(7.2,3.42))
ax=f.add_axes([.178,.189,.78,.656])
ax.grid(axis='x',color='#D0DFEA',ls='--',lw=.65)
ax.set_axisbelow(True)
ax.spines[['left','bottom']].set_color('#98AEBD')
ax.set_xlabel('换搭档后正例落败的次数',labelpad=5.5)
for i,k in enumerate(['gpu_archive','gpu_fresh','cache_archive','cache_fresh']):
    y=3-i
    m=match[k+'_1']['loss']
    obs,mu=m['observed'],m['random']
    lo,hi=m['interval']
    ax.plot([lo,hi],[y+.13]*2,'-',c=blue,lw=2)
    ax.plot([lo,hi],[y+.13]*2,'|',c=blue,ms=8)
    ax.scatter([mu],[y+.13],s=47,color=blue,label=None if i else '等量随机的均值与中间95%范围')
    ax.annotate(f'{mu:.2f}',(mu,y+.13),xytext=(0,7),textcoords='offset points',ha='center',size=10,color=blue)
    ax.scatter([obs],[y-.13],s=53,marker='D',color=green,label=None if i else '双样本实测')
    ax.annotate(str(obs),(obs,y-.13),xytext=(8,-3.5),textcoords='offset points',ha='left',size=11,color=green)
ax.axhline(1.5,color='#C9D6E1',lw=.9)
ax.set_yticks([3,2,1,0],['GPU 原批次','GPU 新批次','缓存原批次','缓存新批次'],fontsize=11)
ax.set_xlim(-.65,19.9);ax.set_ylim(-.45,3.67);ax.set_xticks(range(0,20,2))
ax.legend(ncol=2,loc='lower center',bbox_to_anchor=(.43,1.01),fontsize=10.7)
save(f,5)
if partial:raise SystemExit(0)
direct={t:load(s/t/'direct'/'summary.json') for t in tasks}
test={t:load(s/t/'test'/'summary.json') for t in tasks}
modules={t:load(s/t/'module'/'summary.json') for t in tasks}
f=plt.figure(figsize=(7.2,2.94))
ax=f.add_axes([.204,.188,.761,.65])
ax.set_axisbelow(True)
ax.grid(axis='x',color='#D2DEE9',linestyle='--',lw=.6)
ax.spines[['bottom','left']].set_color('#8193A9')
ax.axvline(0,c=ink,lw=.95)
right=0
for i,(task,arm) in enumerate([('gpu','paired'),('gpu','transfer'),('cache','paired'),('cache','transfer')]):
    v=direct[task][arm]['compare']['frozen']['rep']
    c=blue if arm=='paired' else green
    ax.errorbar(v[0],3-i,xerr=[[v[0]-v[1]],[v[2]-v[0]]],fmt='o' if arm=='paired' else 'D',color=c,ms=6,capsize=5,lw=2)
    ax.annotate(f'{v[0]:.2f}',(v[2],3-i),xytext=(7,-4),textcoords='offset points',fontsize=10.5,color=c)
    right=max(right,v[2])
ax.set_xlim(min(-1,ax.get_xlim()[0]),right+max(2,right*.2))
ax.set_ylim(-.5,3.5)
ax.set_yticks([3,2,1,0],['GPU 域内','缓存迁至 GPU','缓存域内','GPU 迁至缓存'],fontsize=11)
ax.set_xlabel('相对冻结模型的代价降幅（%）')
f.text(.536,.917,'一次生成的平均效果与按训练重复重抽的 95% 区间',ha='center',fontsize=11.7,color=ink)
save(f,6)
f=plt.figure(figsize=(7.2,2.98))
for col,t in enumerate(tasks):
    ax=f.add_axes([.098+.498*col,.19,.372,.6]);prep(ax)
    for j,(k,c,name) in enumerate([('frozen',blue,'冻结'),('paired',green,'域内学习'),('transfer',orange,'异域权重')]):
        vals=[direct[t][k]['saved'],test[t][k+'_4']['saved'],test[t][k]['saved']]
        ax.plot(range(3),vals,c=c,label=name,marker=['o','s','^'][j],ls=['--','-','-.'][j],ms=6)
    ax.set_xticks(range(3),['直接生成','四选','十二选'])
    ax.set_ylabel('节能率（%）' if not col else '回源代价降幅（%）')
    ax.set_title(['GPU 调度','在线缓存'][col],fontsize=11,color=ink,pad=5)
    if col==0:
        f.legend(*ax.get_legend_handles_labels(),ncol=3,loc='upper center',bbox_to_anchor=(.51,1.027),fontsize=10)
save(f,7)
f=plt.figure(figsize=(7.2,4.02))
for idx,(t,keys,names) in enumerate([('gpu',['v4','short','no_drain','paired'],['第四版','短窗口','无恢复','完整']),('cache',['v4','debt_only','paired'],['第四版','只计欠账','完整'])]):
    ax=f.add_axes([.091+.50*idx,.236,.383,.614]);prep(ax)
    vals=[]
    for k in keys:
        row=test[t][k]
        vals.append(100*(row['scenes']['burst']['bad']/(row['n']*128) if idx==0 else row['bad']/row['total']))
    ax.bar(range(len(vals)),vals,width=.58,color=[blue]+[orange]*(len(vals)-2)+[green],zorder=3)
    for i,v in enumerate(vals):
        ax.text(i,v+max(vals)*.025,f'{v:.2f}',fontsize=10.5,ha='center',color=ink)
    ax.set_ylim(0,max(vals)*1.18+.05)
    ax.set_ylabel('超限比例（%）');ax.set_xticks(range(len(vals)),names,fontsize=9.7)
    ax.set_title(['GPU 突发负载','缓存四类负载'][idx],color=ink,pad=9)
f.text(.5,.082,'各保护对照均使用完整组验证选定的代码。第四版使用原有十份保护程序。',color='#4F6278',fontsize=10,ha='center')
save(f,8)
def row(title,k,x,bold=False):
    m='*' if bold else ''
    result=[m+title]
    for t in tasks:
        y=x[t][k]
        result+=[m+format(y['cost'],'.2f' if t=='gpu' else '.4f'),m+format(y['saved'],'.2f')]
    return result
def table(x,methods):
    return [[3.8,2.9,2.8,3.3,2.8],[['方法','显卡能耗','节能率','回源代价','降幅']]+
            [row(title,k,x,k=='paired') for k,title in methods]]
t5=table(direct,[('base','任务参照'),('uniform','均匀抽样'),('frozen','冻结模型'),('random','等量随机'),('paired','域内学习'),('transfer_random','随机迁移'),('transfer','异域权重')])
t6=table(test,[('v4','第四版'),('hand','手工程序'),('frozen','冻结模型'),('random','等量随机'),('paired','域内学习'),('transfer','异域权重')])
for tab in (t5,t6):
    for r in tab[1][1:]:
        for i in range(1,len(r)):
            r[i]=r[i].replace('-','负')
        if tab is t6 and r[0].lstrip('*')=='手工程序':
            for i in (1,2):r[i]='*'+r[i]
dump(out/'tables.json',dict(t5=t5,t6=t6))
print('PASS eight figures and tables 5 and 6')
