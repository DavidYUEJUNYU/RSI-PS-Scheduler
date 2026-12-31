"""Figures and table cells from the archived trials. Run in the repository root."""
import argparse, subprocess, sys
import numpy as np

import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager,pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch,Rectangle
from src.six.io import read,write
from src.six.splits import ROOT
from pathlib import Path

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--out',type=Path,default=ROOT/'replay/six/figures')
p.add_argument('--from-dir',type=Path,default=ROOT/'study6/analysis')
p.add_argument('--preview',action='store_true')
a=p.parse_args()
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
# Rebuild the calibration plot directly from the aggregate observations.
# The first two diagrams are the archived original artwork. The fourth
# legacy diagram is replaced below by the new method rendered from code.
subprocess.run([sys.executable,'-B','-X','utf8',str(ROOT/'figures.py'),
                '--concepts','--output',str(out.resolve())],check=True,cwd=ROOT)

s=a.from_dir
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
def stripe(x,y,w,h,accent,fill='#F6F9FC'):
    area(x,y,w,h,fill,'#B9CEDD',7)
    ax.plot([x+12,x+48],[y+2]*2,color=accent,lw=3,solid_capstyle='round')
def headmark(x,y,j,content,c):
    ax.add_patch(plt.Circle((x,y),10,facecolor=c,edgecolor='none'))
    label(x,y,str(j),10.4,'white',True)
    label(x+17,y,content,12.1,c,True,'left')
f,ax=scene(361)
mute='#446179'
stripe(6,9,179,228,blue,'#F1F7FF')
headmark(25,34,1,'生成条件程序',blue)
label(95,64,'Qwen2.5   1.5B',12.5,ink,True)
for y,k,t in ((83,'R','排序优先级'),(126,'G','候选准入')):
    area(20,y,151,34,'white','#BCD2EA',4)
    label(39,y+17,k,12,blue,True)
    rule(53,y+6,53,y+28,'#C8D8E9')
    label(111,y+17,t,11.4)
label(95,183,'每侧生成 6 段',11.1)
label(95,209,'另有 6 段折叠稿和父代',10.2,mute)
stripe(210,9,206,228,purple,'#F5F3FC')
headmark(231,34,2,'交叉替换与执行',purple)
label(314,63,'准入程序 G',10.4,mute)
for rr in range(13):
    for cc in range(13):
        col='#D8D1F0'
        if rr in (0,12) or cc in (4,6):col='#B1A0DD'
        if (rr,cc) in ((0,6),(12,4)):col=green
        if (rr,cc) in ((0,4),(12,6)):col=orange
        ax.add_patch(Rectangle((261+cc*8.2,80+rr*7.95),6.8,6.6,ec='none',fc=col))
for rr in (0,12):label(241,83+rr*7.95,'R'+str(rr),9.3,purple)
for cc in (4,6):
    u=264+cc*8.2
    v=u-10 if cc==4 else u+10
    rule(u,183,v,190,purple)
    label(v,198,'G'+str(cc),9.2,purple)
label(313,219,'169 组搭配分别复测两批输入',10.2)
stripe(441,9,273,228,green,'#F0F9F7')
headmark(461,34,3,'按证据类型更新',green)
for y,cat,goal,color,fill in [(54,'稳定胜负','低秩微调 Qwen',blue,'#E2EEFC'),
                               (107,'胜负反转','学习搭档的影响',purple,'#ECE8F9'),
                               (160,'约束合格','比较新旧程序代价',orange,'#FCECD9')]:
    area(454,y,244,39,'white','#C4DCD7',5)
    area(456,y+2,84,35,fill,fill,3)
    label(498,y+20,cat,11.2,color,True)
    label(619,y+20,goal,11.2)
label(577,219,'保留反例和被拒绝的组合',10.4,mute)
for left,right in [(187,207),(418,438)]:arrow((left,119),(right,119),ink)
rule(574,238,574,259,green)
rule(574,259,518,259,green);rule(171,259,95,259,green)
arrow((95,259),(95,239),green)
label(348,259,'下一轮继承程序、模型权重与执行反馈',11.4,green,True)
ax.plot([6,714],[281,281],ls=(0,(3,3)),lw=.9,c='#94AABD')
for x,title,detail,co,bg in [(6,'显卡调度','选择实例   控制停顿',blue,'#E8F2FF'),
                         (247,'缓存置换','选择对象   约束未命中率',green,'#E1F4EF'),
                         (488,'在线装箱','选择箱位   满足容量',orange,'#FFF0E1')]:
    area(x,294,226,61,bg,bg,6)
    label(x+113,312,title,12,co,True);label(x+113,337,detail,10.5)
save(f,4)

def money(axes,xlim,marks):
    for i,ax in enumerate(axes):
        ax.grid(axis='x',color='#CCD9E4',ls=(0,(3,2)),lw=.6)
        ax.set_axisbelow(True)
        ax.spines[['bottom','left']].set_color('#98AEBF')
        ax.tick_params(length=2.5)
        ax.set_xlim(*xlim);ax.set_xticks(marks)

def firstcase(z):
    # Two independent panels, first deterministic witness from the training log.
    f=plt.figure(figsize=(7.2,3.13))
    rect=z['gpu']['cases']['story']['cross']
    a=rect['cells']
    assert rect['role']==1
    y=np.array([[v['penalized'] for v in group] for group in a])
    r=[v[0]['position'][0] for v in a];g=[v['position'][1] for v in a[0]]
    axes=[f.add_axes([v,.179,.36,.634]) for v in [.122,.608]]
    for j,axis in enumerate(axes):
        prep(axis);axis.set_ylim(.756,1.059);axis.set_xlim(-.47,1.47)
        axis.set_yticks([.8,.9,1.],['0.80','0.90','1.00'])
        axis.axhline(1.,lw=.85,c=ink,ls=':')
        axis.set_xticks([0,1],[f'排序 R{b}' for b in r])
        axis.set_title(['甲批输入','乙批输入'][j],size=11.1,color=ink,pad=6)
        if not j:axis.set_ylabel('相对目标值',fontsize=10.3)
        for i,col in enumerate((blue,orange)):
            v=y[:,i,j]
            axis.plot([0,1],v,'o-' if not i else 'D--',lw=1.85,ms=5.5,c=col,label=f'准入 G{g[i]}')
            for x,val in enumerate(v):
                dy=6 if val>y[x,1-i,j] else -13.2
                axis.annotate(f'{val:.4f}',(x,val),textcoords='offset points',xytext=(0,dy),
                              color=col,fontsize=10.3,ha='center')
    f.legend(*axes[0].get_legend_handles_labels(),ncol=2,loc='upper center',bbox_to_anchor=(.52,1.023),fontsize=10.6)
    save(f,5)

def attribution(z):
    f=plt.figure(figsize=(7.2,3.35))
    axes=[f.add_axes([x,.175,.327,.69]) for x in (.176,.628)]
    names=['第 3 轮','第 6 轮','第 10 轮','仅低秩','仅响应','十二选一']
    tags=['epoch_r03_frozen','epoch_r06_frozen','direct','raw_lora','head_only','picked']
    color=[blue,blue,green,purple,purple,orange]
    money(axes,(-.3,17.8),[0,4,8,12,16])
    for j,(t,ax) in enumerate(zip(('gpu','cache'),axes)):
        d=z[t];ax.set_ylim(-.64,5.77)
        ax.set_yticks(range(6),names[::-1] if not j else ['']*6,fontsize=10.5)
        for h in (.5,2.5):ax.axhline(h,c='#C4D7E4',lw=.75)
        ax.set_title(['显卡调度','缓存置换'][j],fontsize=12,color=ink,pad=5)
        for k,(tag,col) in enumerate(zip(tags,color)):
            tr=d['contrast'][tag]
            val=tr['effect'];lo,hi=tr['ci']
            y=5-k
            ax.plot([lo,hi],[y]*2,color=col,lw=1.9)
            ax.plot([lo,hi],[y]*2,'|',color=col,ms=5.6)
            ax.scatter(val,y,s=28,color=col,marker='s' if k==5 else 'o')
            point=hi+.58
            if point>14.6:point=lo-.53
            ax.text(point,y,f'{val:.2f}',size=9.9,ha='right' if point<val else 'left',va='center',color=col)
    f.text(.55,.025,'相对相同筛选预算下冻结模型的代价降幅（%）',ha='center',size=10.6,color=ink)
    save(f,6)
def risks(z):
    f=plt.figure(figsize=(7.2,3.05))
    ax=f.add_axes([.111,.19,.523,.694]);prep(ax)
    d=z['gpu']['metrics'];risk=np.array(d['online_12']['mean_used'])[:4,1:]*.5
    xx=np.arange(4)
    for i,(t,co) in enumerate(zip(('低','中','高','突发'),(blue,green,purple,orange))):
        y=risk[i]
        ax.bar(xx+(i-1.5)*.195,y,width=.17,color=co,hatch=['','...','//','\\\\'][i],
               edgecolor='white',linewidth=.3,label=t)
    ax.axhline(0,c=ink,lw=.7)
    ax.axhline(.5,c=red,ls=(0,(4,2)),lw=1.3)
    ax.set_xticks(xx,['25.00','41.67','61.11','77.78'])
    ax.set_yticks([-.1,0,.1,.2,.3,.4,.5]);ax.set_ylim(-.135,.54)
    ax.set_ylabel('超阈率增量（百分点）',fontsize=10.5)
    ax.set_xlabel('参考字符间隔（毫秒）',fontsize=10.5)
    ax.legend(ncol=4,loc='lower center',bbox_to_anchor=(.50,1.005),columnspacing=1.,handlelength=1.1,fontsize=10)
    a=f.add_axes([.713,.19,.271,.694])
    a.set_title('感知超限比例',fontsize=11.4,pad=8,color=ink)
    a.set_xlim(0,69);a.set_ylim(-.57,3.52);a.grid(axis='x',lw=.65,color='#D0DFEA',ls='--')
    a.spines[['bottom','left']].set_color('#98AEBF')
    a.tick_params(axis='both',labelsize=9.7,length=2)
    a.set_axisbelow(True)
    a.set_xticks([0,20,40,60]);a.set_yticks([])
    a.set_xlabel('轨迹占比（%）',fontsize=10.5)
    for i,(label,pol,assumption,c) in enumerate([('分档阈值','graded','main',green),
                           ('较低换算量','graded','slowchar',purple),('阈值上界','graded','upper',blue),
                           ('统一阈值','uniform','main',orange)]):
        val=z['gpu']['ablation'][pol]['alternate_groups'][assumption]['dominant']/(16*4*32)*100
        a.text(0,3-i+.18,label,color=ink,fontsize=10)
        a.barh(3-i-.11,val,height=.28,color=c)
        a.text(val+2,3-i-.11,f'{val:.1f}',fontsize=9.3,color=c,va='center')
    save(f,7)

def board(z):
    d=z['gpu']['hardware']['online_12']
    f=plt.figure(figsize=(7.2,3.19))
    axes=[f.add_axes([x,.166,.391,.711]) for x in (.155,.591)]
    allv=[]
    sets=[]
    for k in ('base','v5'):
        rec=[d['energy_'+k],d['pooled_'+k],*[d['scene_'+k][t] for t in ['low','mid','high']],d['time_'+k]]
        sets.append(rec)
        allv.extend([v for row in rec for v in row['ci']])
    lo=min(0,min(allv));hi=max(0,max(allv))
    step=max(1,int(np.ceil((hi-lo)/5./5.))*5)
    for j,(panel,items) in enumerate(zip(axes,sets)):
        low=min(0,min(v['ci'][0] for v in items))
        high=max(0,max(v['ci'][1] for v in items))
        w=max(high-low,3.)
        step=max(1,5*int(np.ceil(w/26)))
        marks=np.arange(np.ceil(low/step)*step,high+w*.05+1.e-9,step)
        money([panel],(low-.10*w,high+.32*w),marks)
        panel.tick_params(axis='x',labelsize=9.5)
        panel.set_yticks(np.arange(6),['用时','高负载','中负载','低负载','按量能耗','同权能耗'] if not j else ['']*6)
        panel.set_ylim(-.6,5.65);panel.axvline(0,color=ink,lw=.8)
        panel.set_title(['参照最小负载','参照第五版'][j],fontsize=11.6,color=ink,pad=7)
        for yy in (3.5,.5):panel.axhline(yy,c='#C5D2DE',lw=.8)
        for i,q in enumerate(items):
            y=5-i
            c=orange if i==5 else (blue if i>1 else green)
            x=q['effect'];l,h=q['ci']
            panel.plot([l,h],[y]*2,color=c,lw=1.6)
            panel.plot([l,h],[y]*2,'|',color=c,ms=6)
            panel.scatter([x],[y],s=26,c=c,marker='s' if i==5 else 'o')
            # Move labels past the zero rule if they would straddle it.
            label_x=(0. if -.23*w<h<0 else h)+.03*w
            panel.text(label_x,y,f'{x:.1f}',size=10,color=c,va='center',
                       bbox=dict(facecolor='white',edgecolor='none',pad=.45))
    f.text(.56,.015,'单卡串行回放的相对降幅及配对区间（%）',ha='center',fontsize=10.4,color=ink)
    save(f,8)
def tables(z):
    q=z['gpu']['metrics'];c=z['cache']['metrics']
    rows=[['方法','同权节能','按量节能','高载超限','突发超限','缓存降本']]
    for label,name in [('第五版','v5'),('第五版换执行器','v5_new'),('基础手工','hand'),('强化手工','expert'),
                       ('冻结模型','frozen_12'),('仅低秩','lora_12'),('完整方法','online_12')]:
        v=q[name]
        key='*' if name=='expert' else ''
        rows.append([('*' if name=='online_12' else '')+label,key+f"{v['saving']:.2f}%",key+f"{v['pooled']:.2f}%",
              str(v['counts'][2]),str(v['counts'][3]),key+f"{c[name]['saving']:.2f}%"])
    sub=[['方案','显卡节能','缓存降本','显卡识别','缓存识别']]
    for label,name,guide in [('完整更新','online','both'),('删除交互','masked','mask'),('打乱搭档','shuffle','shuffle'),
                            ('常数交互','aligned','ones'),('仅二阶余项','onlysurface','surface'),('仅反转','onlyflip','flip')]:
        sub.append([label,*[f"{v['raw_'+name]['saving']:.2f}%" for v in (q,c)],
                    *[f"{100*z[t]['mechanism']['score']['detail'][guide]['avg'][0]:.2f}%" for t in ('gpu','cache')]])
    for i in range(1,5):
        top=max(float(v[i][:-1]) for v in sub[1:])
        for v in sub[1:]:
            if float(v[i][:-1])==top:v[i]='*'+v[i]
    return dict(t5=([3.6,2.5,2.5,2.25,2.25,2.5],rows),t6=([3.6,3.,3.,3.,3.],sub))
z=read(s/'results.json')
firstcase(z);attribution(z);risks(z)
write(out/'tables.json',tables(z))
if not a.preview:board(z)
print('Rendered figures in',out)
