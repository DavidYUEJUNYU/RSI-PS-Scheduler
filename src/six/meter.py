"""Read-only NVML board meter. Never changes clocks, limits or device state."""
from ctypes import CDLL,byref,c_uint,c_ulonglong,c_void_p,c_int
import numpy as np
import threading,time,os,sys
class Sensor:
    def __init__(self):
        self.lib=CDLL('nvml.dll' if os.name=='nt' else 'libnvidia-ml.so.1')
        if self.lib.nvmlInit_v2():raise RuntimeError('GPU sensor unavailable')
        self.handle=c_void_p()
        if self.lib.nvmlDeviceGetHandleByIndex_v2(c_uint(0),byref(self.handle)):raise RuntimeError('no sensor for card 0')
    def read(self):
        h=self.handle
        energy=c_ulonglong()
        power=c_uint()
        temp=c_uint()
        rc=self.lib.nvmlDeviceGetTotalEnergyConsumption(h,byref(energy))
        pc=self.lib.nvmlDeviceGetPowerUsage(h,byref(power))
        tc=self.lib.nvmlDeviceGetTemperature(h,c_uint(0),byref(temp))
        return [None if rc else energy.value/1000.,None if pc else power.value/1000.,None if tc else int(temp.value)]
    def close(self):self.lib.nvmlShutdown()
class Window:
    """Raw clock and sensor series, returned in the same device and time order."""
    def __init__(self,meter,seconds=.05,auxiliary=False):
        self.meter=meter;self.every=seconds
        self.auxiliary=auxiliary
        self.extras=[]
        self.data=[];self.stop=threading.Event()
        self.clock=time.perf_counter()
        self.worker=threading.Thread(target=self.loop,daemon=True)
    def loop(self):
        while not self.stop.wait(self.every):self.record()
    def record(self):
        values=self.meter.read()
        self.data.append([time.perf_counter()-self.clock,*values])
        if self.auxiliary:
            from .metrology import query
            z,stamp,rc=query(self.meter)
            self.extras.append([time.perf_counter()-self.clock,z[2],z[3],z[4],rc[2],rc[3],rc[4]])
    def __enter__(self):
        self.record();self.worker.start()
        return self
    def __exit__(self,*args):
        self.stop.set();self.worker.join();self.record()
    def result(self):
        z=np.array(self.data,dtype=float);t=z[:,0];e=z[:,1];w=z[:,2]
        delta=None
        if np.all(np.isfinite(e)) and np.all(np.diff(e)>=0) and e[-1]>e[0]:
            delta=float(e[-1]-e[0])
        integrated=float(np.trapz(w,t)) if np.isfinite(w).all() else None
        return dict(auxiliary=self.extras,delta_J=delta,integral_J=integrated,t0=float(t[0]),t1=float(t[-1]),data=self.data)
if __name__=='__main__':
    dev=Sensor()
    with Window(dev) as trace:time.sleep(.6)
    r=trace.result()
    print('NVML test',r['delta_J'],r['integral_J'],r['data'][0],r['data'][-1])
    dev.close()
