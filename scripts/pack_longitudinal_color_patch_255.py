"""Exact DC-patch export; verify all non-color Gaussian parameters identical."""
import json,numpy as np,os
from pathlib import Path
root=Path('longitudinal-native-252');f=np.load(root/'constrained/candidate.npz');report={}
for mode,scale in [('day',.35),('night',.55)]:
 d=np.load(root/'relit'/f'{mode}.npz');assert all(np.array_equal(f[k],d[k]) for k in ['means','scales','quats','opacities']);assert np.array_equal(np.float32(f['sh'][:,1:]*np.float32(scale)),d['sh'][:,1:]);p=root/'relit'/f'longitudinal-{mode}-dc.bin';np.asarray(d['sh'][:,0],dtype='<f4').tofile(p);report[mode]={'points':len(f['means']),'geometryAllEqual':True,'restScale':scale,'patchBytes':p.stat().st_size,'fullPlyBytes':(root/'relit'/f'shared-longitudinal-{mode}.ply').stat().st_size}
json.dump(report,open(root/'relit/color-patch-report.json','w'),indent=2);print(report)
