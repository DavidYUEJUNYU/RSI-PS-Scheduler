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
p.add_argument('--out',type=type(ROOT),default=ROOT/'replay'/'v4'/'figures')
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
for i in (1,2,3):
    for ext in ('pdf','png'):
        nm=f'fig{i}.{ext}'
        shutil.copyfile(ROOT/'figures'/nm,out/nm)

s=ROOT/'study4'
tasks=('gpu','cache')
summary,late,swap,training=[{t:load(s/t/m) for t in tasks}
    for m in ['summary.json','budget/summary.json','swaps.json','statistics.json']]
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
label(697,30,'单轮最多十六种组合',10.7,muted:='#4F6278',False,'right')
cols=[(20,150,'#E1EDFC',blue,'诊断与编程','约束反馈与父程序','排序代码', '否决代码'),
      (198,148,'#EAEEFC',purple,'交叉执行','固定一段替换另一段','样本甲','样本乙'),
      (374,150,'#DCF3EF',green,'筛选训练偏好','合并相同动作证据','至少两种搭配','两批胜负一致'),
      (552,148,'#FDEBD7',orange,'分开更新','继承获胜程序','按偏好微调模型','无证据保留参数')]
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
            for u in range(4):
                for v in range(4):
                    ax.add_patch(Rectangle((x+13+69*j+u*13,134+v*11),11,9,fc=(purple if (v,u)==(2,1) else '#B4C4ED' if u==1 or v==2 else '#E6E9F6'),ec='none'))
    if i<3:arrow((x+w+2,119),(cols[i+1][0]-2,119),ink)
rule(626,190,626,217,green);rule(626,217,537,217,green);rule(184,217,94,217,green);arrow((94,217),(94,190),green)
area(185,204,350,24,'#F6F9FC','#F6F9FC')
label(360,216,'下一轮读取获胜程序、更新后的生成器与执行摘要',10.6,green,True)
arrow((273,242),(273,264),purple);arrow((451,242),(451,264),purple)
for x,title,first,second,col,face in [(6,'GPU 调度','忙卡排序与合并否决','能耗、等待与感知风险',blue,'#E7F1FC'),
                                        (369,'在线缓存','淘汰排序与接纳否决','回源代价与未命中率',green,'#E3F5F1')]:
    area(x,266,345,85,face,col)
    label(x+66,308,title,12.8,col,True);rule(x+129,280,x+129,337,col)
    label(x+236,293,first,11.5);label(x+236,322,second,11)
save(f,4)

f=plt.figure(figsize=(7.2,3.42))
ax=f.add_axes([.108,.165,.862,.715]);prep(ax)
groups=['候选比较','合并样本','行为去重','双样本一致','实际选取']
ind=np.arange(5)
for j,task in enumerate(tasks):
    vals=training[task]['fixed']['support']
    n=[vals['total'],vals['pooled_stable'],vals['distinct_stable'],vals['robust_stable'],swap[task]['paired']['selected']]
    colors=(blue,green)
    xs=ind+(j-.5)*.35
    ax.bar(xs,n,.31,color=colors[j],hatch=['','///'][j],edgecolor='white',lw=.4,label=('GPU 调度','在线缓存')[j])
    for h,v in zip(xs,n):ax.text(h,v+5,str(v),ha='center',va='bottom',fontsize=11,color=colors[j],weight='bold')
ax.set_ylim(0,345);ax.set_yticks([0,75,150,225,300]);ax.set_ylabel('偏好候选数（对）')
ax.set_xticks(ind,groups);ax.legend(ncol=2,loc='upper right',bbox_to_anchor=(1,1.22))
save(f,5)

case=load(s/'gpu'/'rounds'/'paired_00_1.json')
m={(z['i'],z['j']):z['all'] for z in case['matrix']}
f,ax=scene(294)
label(369,22,'原排序',13.4,blue,True)
label(600,22,'新排序',13.4,blue,True)
label(16,22,'约束比不超过一时合格',11,muted,False,'left')
for i,col in enumerate((1,3)):
    y=43+117*i
    area(10,y,207,107,'#EDF2F8','#CEDBE7',5)
    label(112,y+35,('否决程序一','否决程序三')[i],13,ink,True)
    label(112,y+73,('能耗较高但始终合格','换排序后风险超限')[i],10.7,muted)
    for j in range(2):
        e=m[j,col]
        x=260+j*231
        win=(j==0 and i==1) or (j==1 and i==0)
        tone=red if e['risk']>1 else green if win else muted
        area(x,y,219,107,'#FCE9E8' if e['risk']>1 else '#DFF5ED' if win else '#F8FAFC',tone,5)
        label(x+109,y+24,'超限' if e['risk']>1 else '胜出' if win else '合格',11,tone,True)
        label(x+109,y+54,f"{e['cost']:.2f} 焦耳",14,ink,True)
        label(x+109,y+84,f"最大约束比  {e['risk']:.3f}",11.2,tone)
save(f,6)

f=plt.figure(figsize=(7.2,2.98))
for j,t in enumerate(tasks):
    ax=f.add_axes([.118+j*.5,.11,.36,.68])
    ax.set_title(('GPU 调度','在线缓存')[j],fontsize=11.5,color=ink,pad=5)
    names=['whole','pooled','distinct','paired']
    for i,rule_name in enumerate(names):
        vals=swap[t][rule_name];total=vals['comparisons'];left=0
        for k,c0,tx in [('win',green,'white'),('tie','#CFDCE8',ink),('loss',red,'white')]:
            v=vals['all'].get(k,0)
            if v:
                w=v/total;ax.barh(3-i,w,.7,left=left,color=c0,label=k)
                ax.text(left+w/2,3-i,str(v),fontsize=9.6 if w<.11 else 10.5,va='center',ha='center',color=tx)
                left+=w
    ax.set_yticks(range(3,-1,-1),['整套','合并','去重','双样本'])
    ax.set_xlim(0,1);ax.set_xticks([]);ax.tick_params(axis='y',length=0,pad=4)
    for sp in ax.spines.values():sp.set_visible(False)
f.legend(handles=[Rectangle((0,0),1,1,fc=c) for c in (green,'#CFDCE8',red)],labels=['原偏好胜','平局','原偏好负'],
         loc='upper center',bbox_to_anchor=(.5,1.02),ncol=3,fontsize=10.7)
f.text(.5,.041,'各段长度表示行内占比，数字为更换搭档后的比较次数。',ha='center',fontsize=9.6,color=muted)
save(f,7)

f=plt.figure(figsize=(7.2,4.02))
for j,t in enumerate(tasks):
    ax=f.add_axes([.109+j*.5,.195,.357,.62]);prep(ax)
    xx=np.arange(2)
    top=30 if t=='gpu' else 17
    for i,k in enumerate(['paired','paired_safe']):
        result=late[t][k]
        vals=[result['vs']['base'][0],result['fraction']*100]
        color=[blue,green][i]
        pos=xx+(i-.5)*.38
        ax.bar(pos,vals,.34,color=color,edgecolor='white',hatch=['','///'][i],lw=.4)
        for x,y in zip(pos,vals):
            ax.text(x,y+.025*top,f'{y:.2f}',ha='center',va='bottom',fontsize=10.2,color=color,weight='bold')
    ax.set_ylim(0,top);ax.set_xlim(-.55,1.55)
    ax.set_yticks([0,5,10,15,20,25] if t=='gpu' else [0,4,8,12,16])
    ax.set_ylabel('比例（%）',fontsize=10.5)
    ax.set_xticks(xx,[('节能率','代价降幅')[j],'轨迹超限率'])
    ax.set_title(('GPU 调度','在线缓存')[j],fontsize=12,color=ink,pad=6)
f.legend(handles=[Rectangle((0,0),1,1,fc=c,hatch=h,ec='white') for c,h in ((blue,''),(green,'///'))],
         labels=['原程序','加入前缀保护'],loc='upper center',bbox_to_anchor=(.5,1),ncol=2)
f.text(.5,.045,'两项任务各含十份策略，每份策略均在四个主场景上回放一百个新种子。',ha='center',fontsize=9.8,color=muted)
save(f,8)
def rows(data,menu):
    tab=[['方法','版本数','能耗','调度达标','回源代价','缓存达标']]
    for key,title in menu:
        row=[title,str(data["gpu"][key]["n"])]
        for t,prec in (('gpu',2),('cache',4)):
            if key in data[t]:
                a=data[t][key];prefix='*' if title.startswith('*') else ''
                row.extend([prefix+format(a['cost'],'.'+str(prec)+'f'),prefix+str(a['ok'])])
            else:row.extend(['不适用','不适用'])
        tab.append(row)
    return [[3.0,2.0,2.6,2.6,2.8,2.6],tab]
t5=rows(summary,[('base','任务参照'),('third','第三版'),('manual','手工程序'),('start','共同起点'),
                 ('fixed','冻结组'),('whole','整套组'),('pooled','合并组'),('paired','*双样本组'),
                 ('only_rank','仅改排序'),('only_gate','仅改否决')])
t6=rows(late,[('base','任务参照'),('third','第三版'),('paired','原程序'),('paired_safe','*加入保护'),
              ('manual_selected','手工选定'),('paired_selected','*双样本选定')])
dump(out/'tables.json',dict(t5=t5,t6=t6))
print('PASS eight plots and tables 5 and 6')
