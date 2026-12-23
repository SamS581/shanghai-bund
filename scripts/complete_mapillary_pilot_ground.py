"""Explicitly inferred photographic ground completion below observed atlas.
Use single-source static samples and bounded small-hole inpaint only; never
count a filled pixel as multi-view observed. Whole holdout positions excluded.
"""
import argparse,json
from pathlib import Path
import numpy as np,cv2
from scipy.ndimage import distance_transform_edt
from PIL import Image
from reconstruct_mapillary_pilot_ground import worldgrid,rectified,eval_holdout,STEP,B
p=argparse.ArgumentParser();p.add_argument('prepared',type=Path);p.add_argument('ground',type=Path);p.add_argument('out',type=Path);p.add_argument('report',type=Path);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True);cv2.setNumThreads(2)
poses=json.load(open(a.prepared/'poses.json'))['poses'];train=[p for p in poses if p['role']=='train'];held=[p for p in poses if p['role']=='holdout'];assert len(train)==10
g=json.load(open(a.ground/'ground.json'));plane=g['planeYXZ'];observed=np.array(Image.open(a.ground/'ground.webp').convert('RGBA'));seen=observed[...,3]>200
X,Z=worldgrid();centers=np.array([p['cameraLocalM'] for p in train]);order=np.argsort(centers[:,2]);cx=np.interp(Z.ravel(),centers[order,2],centers[order,0]).reshape(Z.shape);inside=(abs(X-cx)<7.5)
best=np.full(X.shape,1e9,np.float32);rgb=np.zeros((*X.shape,3),np.uint8);single=np.zeros(X.shape,bool)
for p in train:
 c,m,d,*_=rectified(a.prepared,p,X,Z,plane);good=m&inside&~seen&(d<13)&(d<best);best[good]=d[good];rgb[good]=c[good];single|=good
# Small unsupported holes near an observed or single-source ground texel.
merged=np.where(seen[...,None],observed[...,:3],rgb);has=seen|single;dist=distance_transform_edt(~has)*STEP
_,lab,stats,_=cv2.connectedComponentsWithStats((~has&inside).astype(np.uint8))
small=(lab>0)&(stats[lab,cv2.CC_STAT_AREA]*STEP*STEP<.40)&(dist<.28)&~has&inside
if small.any():result=cv2.inpaint(merged,np.uint8(small)*255,4,cv2.INPAINT_TELEA);rgb[small]=result[small]
complete=single|small;fill=np.dstack([rgb,complete.astype(np.uint8)*255]);Image.fromarray(fill).save(a.out/'ground-inferred.webp',quality=91,method=4)
full=np.where(seen[...,None],observed,fill)
score=eval_holdout(a.prepared,held,train,X,Z,plane,full)
# Choose a fully supported real patch for the remaining modeled granite fallback.
# Maximize alpha and moderate texture; avoid shadows/large color discontinuities.
n=56;bestpatch=None;bestscore=1e9
for y in range(0,seen.shape[0]-n,14):
 for x in range(0,seen.shape[1]-n,14):
  m=seen[y:y+n,x:x+n]
  if m.mean()<.99:continue
  patch=observed[y:y+n,x:x+n,:3]
  c=patch.mean((0,1));std=patch.std((0,1)).mean();delta=np.abs(c-np.array([128,128,132])).mean()
  score0=std+.3*delta
  if score0<bestscore:bestscore=score0;bestpatch=patch.copy()
if bestpatch is None:raise RuntimeError('No observed photographic tile')
tile=np.concatenate([bestpatch,bestpatch[:,::-1]],1);tile=np.concatenate([tile,tile[::-1]],0)
Image.fromarray(tile).resize((256,256),Image.Resampling.LANCZOS).save(a.out/'ground-fallback-tile.webp',quality=94)
out={'source':'andreymaznyak / Mapillary CC BY-SA 4.0, sampled and inpainted','observedAreaM2':g['observedAreaM2'],'singleSourceInferredAreaM2':float(single.sum()*STEP*STEP),'smallHoleInferredAreaM2':float(small.sum()*STEP*STEP),'heldoutCompletedAppearance':score,'limits':'Inferred texture only; original observed atlas unchanged. Repeating tile fallback separately modeled, not a measured surface.'}
a.report.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
