"""Keep stronger existing day field, add only constrained geometry in its
uncovered nearby neighborhoods; train actual daylight colors. No withheld
photo is inspected in candidate synthesis."""
import json,numpy as np
from pathlib import Path
from scipy.spatial import cKDTree
from photoreal_ply import export_ply
a=Path('day-native-248');old=np.load(a/'old-day.npz');d=np.load(a/'initial.npz');keys=['means','scales','quats','opacities','sh'];dist=cKDTree(old['means']).query(d['means'],workers=3)[0];sc=np.exp(d['scales']).max(1);op=1/(1+np.exp(-d['opacities']));col=np.clip(.5+d['sh'][:,0]*.2820947918,0,1)
k=(dist>2.)&(dist<35)&(op>.08)&(sc<25)&(col.mean(1)>.15);ix=np.flatnonzero(k);new={f:d[f][ix].copy() for f in keys};new['opacities'][:]=-1.8;new['scales']-=.25
p={f:np.concatenate([old[f],new[f]]) for f in keys};np.savez_compressed(a/'warm-initial.npz',**p,step=np.array(0));export_ply(a/'warm-initial.npz',a/'train/init.ply')
m=json.load(open(a/'manifest.json'));m['initialGaussians']=len(p['means']);m['oldDayGaussians']=len(old['means']);m['additionalConstrainedSeeds']=len(ix);json.dump(m,open(a/'manifest.json','w'),indent=2)
print(len(old['means']),len(ix),len(p['means']))
