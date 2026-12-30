from .pilot import *
c=[]
for expr in ['gain - load','gain - cost','gain + value - risk','gain - past','gain','gain - loss','0']:
    for credit in [.94]:
        for penalty,queue in [(10.,45.),(10.,60.),(10.,75.),(10.,100.),(24.,80.)]:
            c.append(gp(f'{expr.replace(" ","")}|{penalty}-{queue}',(expr,expr),p13=12.,p7=4.5,p10=credit,p6=5.7,p8=14.,p14=5.3,p18=3.,p11=penalty,p19=queue,p3=queue))
pilot(c,544,start=8900)
