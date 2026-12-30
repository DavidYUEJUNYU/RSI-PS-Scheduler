from .cpilot import *
from itertools import product
c=[]
for h,a,p,add in product([.0025,.01],[.15,.3,.6],[1.,.5],[1.,1.35]):
    for expr in ['gain - risk - past - loss','-loss - risk * 0.25','-loss','-loss - risk * 0.5','gain - risk - risk','value - risk - loss']:
        c.append(cp(f'{expr.replace(" ","")}|{h}-{a}-{p}-{add}',(expr,'1'),p3=p,p7=6.,p8=h,p9=a,p10=add,p11=24.))
pilot(c,144,6800,SCENES[:4])
