from .pilot import *
c=[]
for expr in ['gain - load','gain - cost','gain + value - risk','gain - past','gain','gain - loss']:
    for ceiling in [11.5,14.]:
        for penalty,queue in [(0.,0.),(10.,0.),(10.,32.),(10.,45.),(1.,42.)]:
            c.append(gp(f'{expr.replace(" ","")}|{ceiling}-{penalty}-{queue}',(expr,expr),p13=12.,p7=4.5,p10=.94,p6=5.7,p8=ceiling,p14=4.8,p18=3.,p11=penalty,p19=queue))
pilot(c,640,start=7100)
