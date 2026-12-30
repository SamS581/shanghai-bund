"""Do old CP1275 two inferred stand-ins and named CP1335 true map towers
represent the same source silhouettes despite different world footprints?
No native mutation or actual render. Public named map candidate only."""
import json,numpy as np
from pathlib import Path
from scipy.spatial import ConvexHull
from PIL import Image,ImageDraw
P=Path.cwd();R=P/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);old=json.load((R/'original-corridor-middle-left-pair-solid-anchor-prep-private.json').open());new=json.load((P/'named-raffles-towers-frozen-private.json').open())['towers'];C=json.load((R/'original-corridor-middle-pudong-holdout-cameras-private.json').open());rows=[]
def oldverts(a):
 v=np.array(a['vertices']);return np.concatenate([v,v+np.asarray(a['backVector'])])
def newverts(a):
 v=np.asarray(a['footprint']);return np.concatenate([np.c_[v,np.full(len(v),a['baseZ'])],np.c_[v,np.full(len(v),a['roofZ'])]])
def mask(V,c):
 O=B@np.array(c['cameraLocalM']);A=np.asarray(c['cameraFrame'])@B.T;v=(V-O)@A.T;uv=np.array(c['principal'])+c['focalPx']*v[:,:2]/v[:,2:];poly=uv[ConvexHull(uv).vertices];W,H=c['resolution'];im=Image.new('L',(W,H));ImageDraw.Draw(im).polygon([tuple(q)for q in poly],fill=1);return np.asarray(im)>0,uv,poly
for c in C:
 row=c['row'];assert c['part']=='holdout';A=[mask(oldverts(a),c)for a in old];N=[mask(newverts(a),c)for a in new.values()];overlap=[]
 for i,(a,p,q) in enumerate(A):
  for j,(b,r,s)in enumerate(N):
   both=int((a&b).sum());union=int((a|b).sum());overlap.append(dict(oldName=old[i]['name'],newName=list(new)[j],iou=both/union,oldCovered=both/int(a.sum()),newCovered=both/int(b.sum()),oldArea=int(a.sum()),newArea=int(b.sum())))
 rows.append(dict(row=row,pairs=overlap));print(row,[(r['oldName'],r['newName'],round(r['iou'],3))for r in overlap],flush=True)
(P/'raffles-replacement-source-overlap-private.json').write_text(json.dumps(dict(views=rows,limits='Projected convex silhouette overlap of old inferred stand-ins and named fixed map buildings using existing whole source poses. Physical footprints differ; overlap is source identity evidence, not same world geometry or visual acceptance. Replacement not overlay. Existing surrounding native surfaces unchanged.'),indent=2))
