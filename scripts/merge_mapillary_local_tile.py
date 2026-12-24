"""Merge a trained local tile back into the prior shared field without
duplicating retained prior points or changing unselected global parameters."""
import argparse,numpy as np,json
from pathlib import Path
p=argparse.ArgumentParser()
for k in ['previous','local','index','out','report']:p.add_argument(k,type=Path)
a=p.parse_args();g=np.load(a.previous);l=np.load(a.local);i=np.load(a.index);assert len(np.unique(i))==len(i) and np.all(i>=0) and np.all(i<len(g['xyz'])) and len(l['xyz'])>=len(i)
r={}
for k in g.files:
 v=g[k].copy();v[i]=l[k][:len(i)];r[k]=np.concatenate([v,l[k][len(i):]],axis=0);assert np.isfinite(r[k]).all()
np.savez_compressed(a.out,**r);a.report.write_text(json.dumps({'previousCount':len(g['xyz']),'updatedPriorCount':len(i),'additionalCount':len(l['xyz'])-len(i),'mergedCount':len(r['xyz']),'limits':'Exact index replacement, no duplicate retained points. Validate global and local whole-photo holdouts before shipping.'},indent=2)+'\n')
