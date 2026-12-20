"""Rebuild eight colour figures from the supplied calibration and experiment logs."""
from pathlib import Path
import argparse,csv,json
import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager as fm, pyplot as plt
import shutil
from collections import Counter
from PIL import Image
from matplotlib.ticker import FormatStrFormatter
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

# Original diagrams are assets, not stochastic scripts. Keep their archived pixels.
for i in (1,2,4):
    src=ROOT/'illustrations'/f'fig{i}.png'
    dst=a.output/f'fig{i}.png'
    shutil.copyfile(src,dst)
    with Image.open(src) as picture:
        w,h=picture.size
        picture.convert('RGB').save(dst.with_suffix('.pdf'), resolution=w/6.02)

blue='#1664AB';orange='#D97B20';teal='#128579';violet='#8056BA'
ink='#172940';red='#C53C49'
def chart(ax):
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#D8E3F0',linewidth=.68,linestyle='--',dashes=(3,2))
    ax.spines[['bottom','left']].set_color('#7E92AA')
    ax.tick_params(axis='both',length=3,color='#77889D',pad=3,labelsize=9)
    return ax
def one(height,left,bottom,right,top):
    fig=plt.figure(figsize=(6.02,height))
    return chart(fig.add_axes([left,bottom,right-left,top-bottom]))
def key(ax,n=3,top=1.01,sz=9.4):
    ax.legend(ncol=n,loc='lower center',bbox_to_anchor=(.5,top),fontsize=sz,
              handlelength=2,handletextpad=.48,columnspacing=1.3,borderaxespad=0.2)
def vector(k):return np.array([float(row[k]) for row in PS])
x=vector('ref_tbt_ms'); y=vector('jnd_ms')
z=vector('jnd_order_controlled_ms')
ax=one(3.92,.115,.16,.975,.87)
ax.set(xticks=x,xticklabels=[f'{n:.2f}' for n in x],xlabel='参考字符间隔（毫秒）',
       ylabel='辨别阈值（毫秒）',ylim=(2,17),xlim=(19,86),yticks=[2,4,6,8,10,12,14,16])
ax.errorbar(x,y,yerr=[y-vector('jnd_ci_lo'),vector('jnd_ci_hi')-y],fmt='o',color=blue,markersize=6.7,
            ecolor=blue,elinewidth=1.5,capsize=5,mec='white',mew=1,label='实测阈值与区间',zorder=5)
ax.plot(x,np.polyval(np.polyfit(x,y,1),x),ls='--',color=teal,lw=1.9,label='线性拟合')
ax.plot(x,z,ls=':',marker='s',ms=5.5,mfc='white',mec=orange,mew=1.5,color=orange,
        lw=1.7,label='顺序校正',zorder=4)
for j,(u,v) in enumerate(zip(x,y)):
    ax.annotate(f'{v:.2f}',xy=(u,v),xytext=(7,16 if j in [1,2] else 6),textcoords='offset points',color='black',fontsize=9.3)
key(ax)
save(3)
if a.concepts:raise SystemExit
r=a.input/'results'
def data(n):return json.loads((r/(n+'.json')).read_text(encoding='utf8'))
with (r/'trials.csv').open() as fp:track=list(csv.DictReader(fp))
summary=data('summary')
labels={'fixed':'固定感知','random':'随机搜索','rsi':'递归改进','blind':'独立提案'}
colors={'fixed':orange,'random':teal,'rsi':blue,'blind':violet}
# Draw coincident stages as concentric markers, explicitly reporting identical starts.
ax=one(2.92,.135,.207,.98,.841)
for rep,(mk,ls,c) in enumerate(zip('os^',['-','--',':'],[blue,teal,violet])):
    t=[z for z in track if z['method']=='rsi' and int(z['rep'])==rep]
    ys=[data('initial')['e']]+[float(z['chosen_e']) for z in t[::2]]
    ax.plot(range(6),ys,color=c,marker=mk,mfc='white' if rep<2 else c,mew=1.3,ms=[8,5.0,3.5][rep],
            ls=ls,lw=1.85,label='重复'+str(rep+1))
    ax.text(5.18,ys[-1],f'{ys[-1]:.2f}',fontsize=9.3,ha='left',va='center')
ax.set(xlim=(-.18,5.94),xticks=range(6),xlabel='改进轮次',ylabel='千词元能耗（焦耳）',
       yticks=[1700,1750,1800,1850],ylim=(1675,1888))
key(ax,sz=9)
save(5)
# Risk deltas in percentage points. The last category has exactly zero risk.
ax=one(2.46,.14,.184,.983,.814)
centers=np.arange(4)
for j,k in enumerate(['fixed','random','blind','rsi']):
    d=np.array(summary[k]['main']['v'])-summary['base']['main']['v']
    ax.bar(centers+(j-1.5)*.199,d,width=.171,facecolor=colors[k],edgecolor=colors[k],
           lw=.5,label=labels[k],zorder=3)
    if k=='rsi':
        for u,v in enumerate(d[:3]):
            ax.text(u+.295,v-.024,f'{v:.3f}',ha='center',va='top',fontsize=8.7)
ax.axhline(0,lw=.9,color=ink)
if all(summary[k]['main']['v'][3]==0 for k in [*labels,'base']):
    ax.text(3,-.052,'各组均为零',ha='center',va='center',fontsize=9.3)
ax.set(xticks=centers,xticklabels=['第一档','第二档','第三档','第四档'],
       ylabel='风险增量（百分点）',ylim=(-.435,.025),yticks=[-.4,-.3,-.2,-.1,0],xlim=(-.58,3.5))
ax.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
key(ax,n=4,sz=8.9)
save(6)
# Bubbles are exact unique operating points. Size monotonically encodes frequency.
coords=Counter((float(x['dv']),float(x['proposed']),x['outcome']!='constraints') for x in track if x['method']=='rsi')
ax=one(2.49,.14,.235,.983,.9)
ax.axvspan(-.15,.5,fc='#E7F3F4',zorder=0)
ax.axvline(.5,ls='--',lw=1.15,color=teal)
ax.text(.57,1370,'风险上限',ha='left',va='center',fontsize=8.7)
for ok,c,mk,name in [(True,blue,'o','约束内'),(False,red,'^','越界')]:
    z=[(d,e,n) for (d,e,feasible),n in coords.items() if feasible==ok]
    ax.scatter([d for d,e,n in z],[e for d,e,n in z],edgecolors='white',linewidths=.55,
               color=c,s=[38+13*n for d,e,n in z],marker=mk,label=name,zorder=4)
    for d,e,n in z:
        if n>=5:
            ax.annotate(f'{n}次',xy=(d,e),xytext=(-10,4) if e<1200 else (8,0),
                        textcoords='offset points',va='center',ha='right' if e<1200 else 'left',fontsize=8.8)
ax.set(xlim=(-.17,5.04),ylim=(965,1810),xticks=range(6),yticks=[1000,1200,1400,1600,1800],
       xlabel='最大分档风险增量（百分点）',ylabel='千词元能耗（焦耳）')
ax.legend(loc='upper right',fontsize=9.1,ncol=2,columnspacing=.8,handletextpad=.22,markerscale=.82)
save(7)
# Equal policies have equal data. The second panel uses its own scale for small effects.
fig=plt.figure(figsize=(6.02,3.46))
for pos,idxs in enumerate([[0,3],[1,2,4]]):
    ax=chart(fig.add_axes([[.104,.163,.314,.657],[.555,.163,.425,.657]][pos]))
    order=['low','mid','high','burst','shift']
    title=['低负载','中负载','高负载','突发负载','构成变化']
    xx=np.arange(len(idxs))
    for j,k in enumerate(['fixed','blind','rsi']):
        v,lo,hi=np.array([summary[k][order[i]]['vs_base'] for i in idxs]).T
        off=(j-1)*.24
        ax.bar(xx+off,v,width=.212,color=colors[k],label=labels[k],zorder=3,
               yerr=[v-lo,hi-v],error_kw=dict(capsize=2.6,lw=1,ecolor=ink,capthick=1))
        if k=='rsi':
            for u,val,upper in zip(xx+off,v,hi):
                ax.text(u,upper+(.95 if not pos else .058),f'{val:.2f}',ha='center',va='bottom',fontsize=8.7)
    if not pos:
        ax.set(ylim=(0,33),yticks=[0,5,10,15,20,25,30],ylabel='相对节能率（%）')
        handles,names=ax.get_legend_handles_labels()
    else:
        ax.set(ylim=(0,2.08),yticks=[0,.5,1,1.5,2])
        ax.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    ax.set(xticks=xx,xticklabels=[title[i] for i in idxs],xlim=(-.5,len(idxs)-.5))
fig.legend(handles,names,ncol=3,loc='upper center',bbox_to_anchor=(.52,.995),
           fontsize=9.5,columnspacing=1.45,handlelength=1.7,handletextpad=.53)
save(8)
