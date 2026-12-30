from .cpilot import *
from itertools import product
c=[]
for p,d,add,offset in product([1.,.5],[.01,.025,.045,.08],[.125,.5,1.],[0.,2.,6.]):
    for expr in ['gain - risk - past - loss','gain - risk','-loss - risk * 0.25','-loss','-risk','gain - past - risk']:
        c.append(cp(f'{expr.replace(" ","")}|{p}-{d}-{add}-{offset}',(expr,'1'),p3=p,p7=1.,p8=d,p9=0.,p10=add,p11=offset))
pilot(c,128,6200)
