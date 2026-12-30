"""Disjoint partitions. No API, no clock-dependent seed. Confirmations are out of bounds to training."""
from pathlib import Path
TASKS=('gpu','cache','pack')
REPS=16
DRAWS=32
PICK=12
STEPS=10
WIDTH=6
ROOT=Path(__file__).resolve().parents[2]
ARCHIVE=ROOT/'study6'/'run'
LIVE=('online','nodiag','stable','prompt','blind','urn')
SHARED=('offline','random','pooled')
def folders(root,task,rep):
    return Path(root)/task/f'r{rep:02}'
def ranges(task,rep):
    shift=TASKS.index(task)*2000
    s=10000+shift+rep*20
    return [range(s,s+8),range(s+10,s+18)]
def seed(task,rep):
    return 1882100+TASKS.index(task)*1000+rep
def drawseed(task,rep):
    return 2850000+TASKS.index(task)*1000+rep
def calibration(task):
    a=17000+TASKS.index(task)*500
    return range(a,a+32)
def confirmation(task,amount=256):
    a=20000+TASKS.index(task)*1000
    return range(a,a+amount)
def witnesses(task,g):
    a=25000+TASKS.index(task)*1000+g*60
    return [range(a,a+12),range(a+20,a+32)]
def other(task):
    return 'cache' if task=='gpu' else 'gpu'
