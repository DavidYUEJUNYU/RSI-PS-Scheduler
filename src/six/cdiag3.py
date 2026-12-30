from .cpilot import *
from itertools import product
c=[]
for p,d,add,offset in product([1.,.5],[.9,.97,.99],[.125,.33,.67,1.],[.5,2.]):
    for expr in ['gain - risk - past - loss','gain - risk','-loss - risk * 0.25','-loss','-risk','gain - risk - risk']:
        c.append(cp(f'{expr.replace(" ","")}|{p}-{d}-{add}-{offset}',(expr,'1'),p3=p,p7=4.,p8=d,p9=.03,p10=add,p11=offset))
pilot(c,144,6500)
