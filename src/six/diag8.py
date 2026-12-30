from .pilot import *
c=[]
for expr in ['gain - load','gain - cost','gain + value - risk','gain - past','gain','gain - loss','gain * room - past','gain - past * cost','gain - load * past','gain * room - past * load']:
    for cap in [0.,-45.,-32.]:
        c.append(gp(f'{expr.replace(" ","")}|{cap}',(expr,expr),p13=12.,p7=4.5,p10=.94,p6=5.7,p8=14.,p14=5.2,p18=2.5,p11=12.,p19=105.,p3=105.,p16=-144.,p17=cap))
pilot(c,640,start=8300)
