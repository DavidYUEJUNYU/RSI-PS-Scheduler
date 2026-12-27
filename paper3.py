"""Figures and table cells from the archived trials. Run in the repository root."""
import argparse, shutil
import numpy as np
from statistics import mean
import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager,pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch,Rectangle
from src.experiment import load,dump
from src.sim import ROOT, SCENES
from src.programs import readrows

p=argparse.ArgumentParser()
p.add_argument('--out',type=type(ROOT),default=ROOT/'replay'/'v3'/'figures')
a=p.parse_args()
out=a.out
out.mkdir(exist_ok=True,parents=True)
d=ROOT/'credit_results'
h=load(d/'history.json')
q=load(d/'probe.json')
v=load(d/'summary.json')
u=load(ROOT/'recovery'/'summary.json')
z=ROOT/'recovery'/'calibrated'
f=load(z/'summary.json')
case=load(z/'cases.json')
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

def canvas(height):
    fig=plt.figure(figsize=(7.2,height/100))
    ax=fig.add_axes([0,0,1,1],xlim=(0,720),ylim=(0,height))
    ax.axis('off')
    return fig,ax
def box(x,y,w,h,col,bg,title,rows):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.3,rounding_size=8',lw=1.25,ec=col,fc=bg))
    ax.text(x+w/2,y+h-17,title,ha='center',va='center',color=col,size=11.2,weight='bold')
    for k,tx in enumerate(rows):ax.text(x+w/2,y+h-40-18*k,tx,ha='center',va='center',color=ink,size=10)
def arrow(pts,c=ink,dash=False):
    if len(pts)>2:
        x,y=zip(*pts[:-1]);ax.plot(x,y,lw=1.45,ls='--' if dash else '-',color=c)
    ax.add_patch(FancyArrowPatch(pts[-2],pts[-1],mutation_scale=14,color=c,lw=1.6,arrowstyle='-|>',linestyle='--' if dash else '-'))
fig,ax=canvas(358)
box(30,259,172,83,purple,'#F2EEFC','本地语言模型',['当前参数与残差','上轮执行反馈'])
box(264,259,190,83,purple,'#F2EEFC','诊断与编程',['生成三项预测特征','生成三段报警代码'])
box(514,259,192,83,green,'#E6F7F2','代码检查',['检查变量和语法树','追加特征后重拟合'])
arrow([(203,301),(263,301)],purple);arrow([(455,301),(513,301)],purple)
arrow([(610,258),(610,207),(456,207)],green)
ax.text(540,222,'有效行列',color=green,ha='center',size=10)
box(264,122,190,112,green,'#E6F7F2','完整交叉回放',[])
for i in range(4):
    for j in range(4):
        ax.add_patch(Rectangle((289+36*j,135+16*(3-i)),31,13,ec='white',lw=.6,
                fc=ink if i+j==0 else '#8DC9C2' if i*j==0 else '#3B978F'))
box(30,122,172,88,blue,'#ECF5FE','调度版本',['先检查各档约束','再比较单位能耗'])
arrow([(262,164),(203,164)],blue)
arrow([(116,211),(116,258)],blue)
ax.text(122,233,'继承程序',color=blue,size=10,va='center')
box(514,122,192,69,orange,'#FFF3E6','训练偏好',['固定搭档检验反转'])
arrow([(455,156),(513,156)],orange)
box(264,12,190,75,orange,'#FFF3E6','更新提案模型',['每轮至多两对','低秩分支更新两步'])
arrow([(610,121),(610,49),(455,49)],orange)
arrow([(263,49),(8,49),(8,301),(30,301)],orange,True)
ax.text(128,66,'继承适配器',color=orange,ha='center',size=10)
ax.text(527,65,'有可靠偏好',color=orange,ha='center',size=10)
save(fig,4)

fig,axs=plt.subplots(1,2,figsize=(7.2,3.42))
fig.subplots_adjust(left=.085,right=.98,bottom=.21,top=.82,wspace=.31)
labels=['自由生成','受限语法']
for ax,arms,title in zip(axs,[['free_cross','syntax_cross'],['free_whole','syntax_whole']],['交叉归因组','整套打分组']):
    prep(ax); x=np.arange(2)
    base=np.zeros(2)
    for key,c,lab,hatch in [('stable',green,'方向一致',''),('thin',blue,'支持不足','//'),('reversal',red,'优劣反转','xx'),('tie','#AEC3D7','全部平局','')]:
        vals=np.array([h[k].get(key,0) for k in arms])
        ax.bar(x,vals,.54,bottom=base,color=c,edgecolor='white',label=lab,hatch=hatch,lw=.5)
        for j,v0 in enumerate(vals):
            if v0>=8:ax.text(j,base[j]+v0/2,str(v0),color=ink if key=='tie' else 'white',ha='center',va='center')
        base+=vals
    for j,y in enumerate(base):ax.text(j,y+2.5,'共%d对'%y,ha='center',color=ink,size=10)
    ax.set_xticks(x,labels);ax.set_ylim(0,105);ax.set_yticks([0,25,50,75,100]);ax.set_title(title,pad=7,color=ink)
axs[0].set_ylabel('候选比较数')
fig.legend(*axs[0].get_legend_handles_labels(),loc='lower center',ncol=4,fontsize=10,handlelength=1.5)
save(fig,5)
fig,ax=canvas(294)
m=load(ROOT/'credit/rounds/cross_2_3.json')['matrix']
for j,lab in enumerate(['第一段报警','第三段报警']):
    ax.text(280+272*j,273,lab,ha='center',color=ink,size=12,weight='bold')
for i,lab in enumerate(['原有特征','追加特征']):
    y=161-111*i
    ax.text(71,y+46,lab,ha='center',color=ink,size=11.5,weight='bold')
    for j,col in enumerate((1,3)):
        a=next(k for k in m if (k['row'],k['col'])==(i,col))
        ok=a['ok'];wins=j==1-i
        c=red if not ok else green if wins else blue
        bg='#FEEDF0' if not ok else '#E4F6F1' if wins else '#EDF4FC'
        x=154+j*272
        ax.add_patch(FancyBboxPatch((x,y),252,91,boxstyle='round,pad=.4,rounding_size=6',lw=1.3,ec=c,fc=bg))
        ax.text(x+126,y+67,'优先选择' if wins else '等待越界' if not ok else '满足约束',ha='center',va='center',size=11.4,color=c,weight='bold')
        ax.text(x+126,y+39,'%.2f 焦耳'%a['e'],ha='center',va='center',color=ink,size=11)
        ax.text(x+126,y+17,'等待增量 %.2f 毫秒'%a['dt'],ha='center',va='center',color=ink,size=10)
ax.text(360,15,'同一行只交换报警代码    能耗按每千输出词元计',ha='center',color=ink,size=10)
save(fig,6)
fig,axs=plt.subplots(1,2,figsize=(7.2,2.98))
fig.subplots_adjust(left=.085,right=.978,bottom=.18,top=.84,wspace=.30)
for ax,key,title in zip(axs,['rate','dt'],['回退比例  百分比','最差等待增量  毫秒']):
    prep(ax)
    vv=[u[g][key] for g in ('anchor','cross1','cross3')]
    ax.bar(range(3),vv,width=.64,color=['#99B4D0',blue,green])
    for i,y in enumerate(vv):ax.text(i,y+max(vv)*.038,'%.2f'%y,ha='center',color=ink,size=10.6)
    ax.set_title(title,color=ink,pad=8)
    ax.set_xticks(range(3),['起点','首轮','第三轮']);ax.set_ylim(0,max(vv)*1.19)
    if key=='dt':
        ax.axhline(50,color=red,ls='--',lw=1.6)
        ax.text(1,43,'50 毫秒上限',ha='center',va='center',color=red,size=10.2,
                bbox=dict(boxstyle='round,pad=.17',facecolor='white',edgecolor='none'))
save(fig,7)
fig,axs=plt.subplots(1,2,figsize=(7.2,4.02))
fig.subplots_adjust(left=.095,right=.976,bottom=.18,top=.86,wspace=.31)
for ax,k,title in zip(axs,['e','dt'],['相对基线节能率  百分比','首词元等待增量  毫秒']):
    prep(ax)
    for meth,label,c,mark,off in [('cross3','直接报警',orange,'s',-.12),('cal_cross3','低负载校准',green,'o',.12)]:
        vals=[]
        for i in range(6):
            if i<4:idx=lambda x:x['main']['scenes'][i]
            else:idx=lambda x:x['shift' if i==4 else 'flash']
            ref=idx(case[0])['e']
            rows=[idx(x)[k] for x in case if x['method']==meth]
            vals.append([100*(1-m/ref) if k=='e' else m for m in rows])
        loc=np.arange(6)+off;mu=np.mean(vals,1)
        ax.vlines(loc,np.min(vals,1),np.max(vals,1),color=c,lw=1.5)
        ax.plot(loc,mu,ls='none',marker=mark,ms=7,color=c,label=label)
    ax.axhline(0,ls='-',color='#98A6B6',lw=1)
    if k=='dt':ax.axhline(50,color=red,ls='--',label='等待上限')
    ax.set_title(title,color=ink,pad=9,size=10.6)
    ax.set_xticks(range(6),['低','中','高','突发','快档','窄峰'],size=9.5)
    ax.set_xlim(-.5,5.5)
    ax.set_ylim((-4,43) if k=='e' else (-10,90))
fig.legend(*axs[1].get_legend_handles_labels(),loc='lower center',ncol=3,fontsize=10)
save(fig,8)
t5=[['方法','能耗','风险增量','等待增量','版本数','合格数']]
for k,name in [('base','最小负载'),('old_rsi','初版规则'),('feedback','二版编程'),('repair','二版修复'),('cross3','直接报警'),('rate','到达率'),('cal_plain3','去代码'),('cal_fixed3','冻结组'),('cal_whole3','整套组'),('cal_cross3','交叉组')]:
    x=f[k];bold='*' if k=='cal_cross3' else ''
    t5.append([bold+{'cal_plain3':'原始观测','rate':'仅到达率'}.get(k,name),
               ('*' if k in ('cal_plain3','cal_cross3') else '')+'%.2f'%x['e'],
               '%.3f'%x['dv'],'%.2f'%x['dt'],str(x['n']),bold+str(x['ok'])])
t6=[['设置','原样本数','原改写数','新改写数','有效对数','改派对数']]
for k,name in [('free_whole','自由整套'),('free_cross','自由交叉'),('syntax_whole','语法整套'),('syntax_cross','语法交叉')]:
    x=q[k];b='*' if k=='syntax_cross' else ''
    assert x['probe_total']==18
    t6.append([b+name,str(x['total']),str(x['changed']),str(x['probe_text']),str(x['both']),b+str(x['changed_pairs'])])
dump(out/'tables.json',dict(t5=[[3.3,2.65,2.75,2.7,2.1,2.1],t5],t6=[[3.1,2.5,2.5,2.5,2.5,2.5],t6]))
print('PASS 8 plots and tables 5,6')
