"""Select a local high-resolution warm-start tile and preserve source indices
so optimization can be merged back into the shared geographic model. The
previously declared whole-photo splits are retained exactly."""
import argparse,json
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser()
for n in ['previous','new','previousfine','newfine','model','out','fineout','resume','index','report']:p.add_argument(n,type=Path)
p.add_argument('--context-min-z',type=float,required=True);p.add_argument('--context-max-z',type=float,required=True);p.add_argument('--model-max-z',type=float,default=1e9);p.add_argument('--model-min-z',type=float,default=-1e9);a=p.parse_args()
old=json.load(open(a.previous/'poses.json'))['poses'];new=json.load(open(a.new/'poses.json'))['poses'];newid={q['id'] for q in new};extra=[q for q in old if q['id'] not in newid and a.context_min_z<=q['cameraLocalM'][2]<=a.context_max_z]
poses=sorted(new+extra,key=lambda q:-q['cameraLocalM'][2]);assert len({q['id'] for q in poses})==len(poses)
a.out.mkdir(exist_ok=True,parents=True);a.fineout.mkdir(exist_ok=True,parents=True)
for q in poses:
 id=q['id'];src=a.new if id in newid else a.previous;fine=a.newfine if id in newid else a.previousfine
 for s in ['-rgb.webp','-labels.png']:
  t=a.out/(id+s)
  if not t.exists():t.symlink_to((src/(id+s)).resolve())
 if q['role']=='train':
  t=a.fineout/(id+'-fine.npz')
  if not t.exists():t.symlink_to((fine/(id+'-fine.npz')).resolve())
(a.out/'poses.json').write_text(json.dumps({'source':'andreymaznyak / Mapillary CC BY-SA 4.0','poses':poses},indent=2)+'\n')
m=np.load(a.model);xyz=m['xyz'];idx=np.flatnonzero((xyz[:,2]<a.model_max_z)&(xyz[:,2]>a.model_min_z)&(xyz[:,0]<300))
for k in m.files:assert m[k].shape[0]==len(xyz)
np.savez_compressed(a.resume,**{k:m[k][idx] for k in m.files});np.save(a.index,idx)
report={'source':'andreymaznyak / Mapillary CC BY-SA 4.0','globalGaussians':len(xyz),'localWarmStartGaussians':len(idx),'modelMaxZ':a.model_max_z,'modelMinZ':a.model_min_z,'trainingPhotos':sum(q['role']=='train' for q in poses),'heldoutPhotos':sum(q['role']=='holdout' for q in poses),'contextPhotos':len(extra),'limits':'Local 3D tile optimizes retained prior indices and adds measured seeds. No whole-photo holdout leakage. Future merge must replace original selected indices and append new points, not duplicate the overlap. Field excludes far skyline.'};a.report.write_text(json.dumps(report,indent=2)+'\n');print(report)
