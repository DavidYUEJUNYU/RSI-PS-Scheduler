from .pilot import *
c=[]
for threshold in [0,9,12,15,16]:
    for credit in ([0,3,4.5,6] if threshold==0 else [0]):
        for boost in ([0,2,10,50] if threshold>0 else [0]):
            c.append(gp(f'{threshold}.{credit}.{boost}',('gain - load','gain - load'),p7=6.,p10=.91,p6=6.1,p14=credit,p16=threshold,p17=boost))
pilot(c,512)
