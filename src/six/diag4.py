from .pilot import *
c=[]
for expr in ['gain - load','gain - cost','gain + value - risk','gain - past','gain','gain - loss']:
    for ceiling in [11.,14.]:
        for bound in [1.8,3.,5.]:
            c.append(gp(f'{expr.replace(" ","")}|{ceiling}-{bound}',(expr,expr),p13=11.,p7=5.,p10=.94,p6=5.8,p8=ceiling,p14=4.5,p18=bound))
pilot(c,1400,start=7500)
