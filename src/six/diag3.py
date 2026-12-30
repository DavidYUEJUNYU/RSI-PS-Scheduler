from .pilot import *
c=[]
for expr in ['gain - load','gain - cost','gain + value - risk','gain - loss','gain - past','gain + room - cost']:
    for ceiling in [10.,11.,14.]:
        for cap in (9.,11.,13.):
            c.append(gp(f'{expr.replace(" ","")}|{ceiling}-{cap}',(expr,expr),p13=cap,p7=5.,p10=.94,p6=6.05,p8=ceiling,p14=4.5,p16=0,p17=0))
pilot(c,768,start=6200,scenes=SCENES[:4])
