from .pilot import *
c=[]
for expr in ['gain - load','gain - cost','gain + value - risk','gain - past','gain','gain - loss','gain - past - cost','gain + value','gain - risk','gain + value - load','gain * room - past']:
    for credit in [.94]:
        for cap in [132.,145.,152.]:
            c.append(gp(f'{expr.replace(" ","")}|{cap}',(expr,expr),p13=12.,p7=4.5,p10=credit,p6=5.7,p8=14.,p14=5.,p18=3.,p11=12.,p19=105.,p3=105.,p16=-cap))
pilot(c,624,start=7000)
