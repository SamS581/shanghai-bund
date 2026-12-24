"""Merge a trained local tile back into the prior shared field without
duplicating retained prior points or changing unselected global parameters."""
import argparse,numpy as np,json
from pathlib import Path
p=argparse.ArgumentParser()
for k in ['previous','local','index','out','report']:p.add_argument(k,type=Path)
p.add_argument('--global-resolution',type=float,default=448);p.add_argument('--tile-resolution',type=float,default=640)
a=p.parse_args();g=np.load(a.previous);l=np.load(a.local);i=np.load(a.index);assert len(np.unique(i))==len(i) and np.all(i>=0) and np.all(i<len(g['xyz'])) and len(l['xyz'])>=len(i)
r={}
for k in g.files:
 if k=='kernelScaleRelative':continue
 v=g[k].copy();v[i]=l[k][:len(i)];r[k]=np.concatenate([v,l[k][len(i):]],axis=0);assert np.isfinite(r[k]).all()
assert 0<a.global_resolution<=a.tile_resolution
scale=np.concatenate([g['kernelScaleRelative'] if 'kernelScaleRelative' in g.files else np.ones(len(g['xyz']),np.float32),np.ones(len(r['xyz'])-len(g['xyz']),np.float32)]);scale[i]=a.global_resolution/a.tile_resolution;scale[len(g['xyz']):]=a.global_resolution/a.tile_resolution
r['kernelScaleRelative']=scale
np.savez_compressed(a.out,**r);a.report.write_text(json.dumps({'previousCount':len(g['xyz']),'updatedPriorCount':len(i),'additionalCount':len(l['xyz'])-len(i),'mergedCount':len(r['xyz']),'limits':'Exact index replacement, no duplicate retained points. Validate global and local whole-photo holdouts before shipping.'},indent=2)+'\n')
