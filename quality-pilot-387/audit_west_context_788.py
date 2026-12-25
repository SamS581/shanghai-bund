"""Find modeled west context visible in an actual eye-height view and the
new calibrated 2024 night photo. Render explicit city-only object labels
via mesh BVH raycasts, not a photographic overlay presented as final render.
Source pose has approximate residual, so inspect alignment before projecting."""
import bpy,json,numpy as np,math
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';d=p/'night-west-783';E=np.array(json.load(open(p/'physical-walk-envelope-500.json'))['samples']);z=45.;lat=1.;x=float(np.interp(z,E[:,0],E[:,1]))+lat;manifest=json.load(open(Path.cwd()/'release382/Full-scene/scene-manifest.json'));m=manifest['pavement'];y=sum(np.array(m['planeYXZ'])*[x,z,1])
for q in m['planeBands']:
 lo,hi=q['blendZ'];t=np.clip((z-lo)/(hi-lo),0,1);t=t*t*(3-2*t);y=y*(1-t)+sum(np.array(q['planeYXZ'])*[x,z,1])*t
C=np.array([x,y+1.65,z]);target=np.array([-57,12,44]);fw=target-C;fw/=np.linalg.norm(fw);rr=np.cross(fw,[0,1,0]);rr/=np.linalg.norm(rr);dd=np.cross(fw,rr);R=np.stack([rr,dd,fw]);f=640/(2*np.tan(np.deg2rad(78/2)))
def B(P):return Vector((float(P[0]),float(-P[2]),float(P[1])))
verts=[];faces=[];ids=[];objects=[]
for o in bpy.data.objects:
 if o.type!='MESH' or o.hide_render or bool(o.get('bund_replaced_by_physical',False)) or not o.name.startswith(('solid ','landmark ','Shanghai Tower physical','SWFC physical','Jin Mao physical','Pearl support')):continue
 # Exclude far-bank objects completely, only west context (mean x<40).
 bb=np.array([o.matrix_world@Vector(v) for v in o.bound_box]);
 if bb[:,0].mean()>60:continue
 i=len(objects);objects.append({'name':o.name,'centerWorldM':[float(bb[:,0].mean()),float(bb[:,2].mean()),float(-bb[:,1].mean())],'heightM':float(np.ptp(bb[:,2])),'materials':[ma.name for ma in o.data.materials if ma]});k=len(verts);verts.extend([o.matrix_world@v.co for v in o.data.vertices])
 for q in o.data.polygons:faces.append(tuple(k+j for j in q.vertices));ids.append(i)
tree=BVHTree.FromPolygons(verts,faces,all_triangles=False);ids=np.array(ids)
def cast(C,R,F,W,H,center):
 I=np.full((H,W),-1,'i4');depth=np.zeros((H,W),'f4');C=B(C)
 for y in range(H):
  for x in range(W):
   ray=np.array([(x+.5-center[0])/F,(y+.5-center[1])/F,1.])@R;ray=B(ray);ray.normalize();co,no,j,dis=tree.ray_cast(C,ray,3000.)
   if j is not None:I[y,x]=ids[j];depth[y,x]=dis
 return I,depth
a=json.load(open(d/'camera-784-private.json'));scale=.18;W,H=round(a['size'][0]*scale),round(a['size'][1]*scale);N,D=cast(np.array(a['cameraWorldM']),np.array(a['R']),a['focalPx']*scale,W,H,(a['K'][0][2]*scale,a['K'][1][2]*scale))
I,J=cast(C,R,f*.5,320,320,(160,160))
for i,q in enumerate(objects):
 q['sourceVisiblePixels']=int((N==i).sum());q['eyeVisiblePixels']=int((I==i).sum())
(d/'context-788-private.json').write_text(json.dumps({'objects':objects,'sourceSize':[W,H],'limits':'Approximate camera and reconstructed geometry; labels are model hits not actual source segmentation.'},indent=2));np.savez_compressed(d/'context-788-private.npz',sourceIDs=N,sourceDepth=D,eyeIDs=I,eyeDepth=J)
print('788',len(objects),len(faces),[(i,q['name'],q['eyeVisiblePixels'],q['sourceVisiblePixels']) for i,q in enumerate(objects) if q['eyeVisiblePixels']>100],flush=True)
