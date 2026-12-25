"""Source-training-only ray attribution near reconstructed Bund Center.
Identify remaining misplaced generic buildings rather than editing the
entire skyline. Sky contradiction rays and building rays measured against
actual semantic masks, no whole-photo holdout used."""
import bpy,json,numpy as np
from pathlib import Path
from mathutils import Vector
from mathutils.bvhtree import BVHTree
p=Path('quality-pilot-387');d=p/'bund-center-871';from PIL import Image
meta=[q for q in json.load(open(d/'manifest-private.json')) if q['key'] in [130,160,175,183,199,220,245,275]]
poses={q['id']:q for q in json.load(open('capture/poses.json'))['poses']}
verts=[];f=[];ids=[];objects=[];offset=0
for o in bpy.data.objects:
 if o.type!='MESH' or o.hide_render or not o.name.startswith(('solid building ','landmark ','873 ')):continue
 V=np.array([o.matrix_world@v.co for v in o.data.vertices],dtype='f4')
 if len(V)<3 or V[:,2].max()<10 or V[:,0].mean()>125:continue
 objects.append({'name':o.name,'lo':V.min(0).tolist(),'hi':V.max(0).tolist()});idx=len(objects)-1
 verts.extend([Vector(v) for v in V])
 for poly in o.data.polygons:f.append(tuple(offset+i for i in poly.vertices));ids.append(idx)
 offset+=len(V)
tree=BVHTree.FromPolygons(verts,f,all_triangles=False);ids=np.array(ids,int);results={}
def B(x):return Vector((float(x[0]),float(-x[2]),float(x[1])))
for q in meta:
 C=np.array(q['cameraWorldM']);R=np.array(q['rotationWorldToCamera']);yy,xx=np.mgrid[205:685:4,100:730:4];ray=np.stack([(xx+.5-384)/q['focalPx'],(yy+.5-384)/q['focalPx'],np.ones_like(xx)],-1);ray/=np.linalg.norm(ray,axis=-1,keepdims=True);world=ray@R;local=world@np.array(poses[q['sourceId']]['rotationCameraToWorld']);u=np.mod(np.arctan2(local[...,0],-local[...,2])/(2*np.pi),1.);v=.5-np.arcsin(np.clip(local[...,1],-1,1))/np.pi
 L=np.asarray(Image.open(Path('capture/train')/(q['sourceId']+'-labels.png')));sem=L[np.clip((v*L.shape[0]).astype(int),0,L.shape[0]-1),(u*L.shape[1]).astype(int)%L.shape[1]]
 sky=sem==10;building=np.isin(sem,[2,6,7]); # sky only and actual building labels
 for i in np.flatnonzero((sky|building).ravel()):
  co,no,j,dist=tree.ray_cast(B(C),B(world.reshape(-1,3)[i]).normalized(),3000.)
  if j is None:continue
  idx=int(ids[j]);name=objects[idx]['name'];row=results.setdefault(name,{'object':objects[idx],'sky':{},'building':{}})
  key=str(q['key']);kind='sky' if sky.ravel()[i] else 'building';a=row[kind].setdefault(key,[]);a.append(float(co.z))
rows=[]
for name,rr in results.items():
 sky=rr['sky'];bu=rr['building'];N=sum(len(v) for v in sky.values())
 if N<10:continue
 counts={k:len(v) for k,v in sky.items()};height={k:float(np.percentile(v,10)) for k,v in sky.items() if len(v)>=5};n2=sum(len(v) for v in bu.values());o=rr['object'];cap=float(np.percentile(list(height.values()),25)-.4) if height else None
 rows.append({'name':name,'boundsBlenderM':[o['lo'],o['hi']],'skyRays':N,'skyViews':counts,'actualBuildingRays':n2,'candidateCapM':cap,'observedSkyHeightQ10':height})
rows.sort(key=lambda x:x['skyRays'],reverse=True)
out={'trainingViews':len(meta),'rows':rows[:30],'limits':'Actual source semantic sky ray contradictions, object attribution in current candidate. Candidate caps are diagnostic only, not actual ground-truth heights; independent multi-view evaluation needed.'}
(d/'neighbor-audit-883-public.json').write_text(json.dumps(out,indent=2));print('883',[(q['name'],q['skyRays'],q['candidateCapM']) for q in rows[:10]],flush=True)
