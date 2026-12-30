from .cpilot import *
from itertools import product
c=[]
for h,a,p,add in product([.01,.035],[.05,.15,.3],[1.,.5],[.33,.67,1.]):
    for expr in ['gain - risk - past - loss','gain - risk','-loss - risk * 0.25','-loss','-loss - risk * 0.5','gain - past - risk']:
        c.append(cp(f'{expr.replace(" ","")}|{h}-{a}-{p}-{add}',(expr,'1'),p3=p,p7=6.,p8=h,p9=a,p10=add,p11=24.))
pilot(c,112,6500,SCENES[:4])
