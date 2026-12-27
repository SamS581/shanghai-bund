"""Actual selected physical hotel wall quads, existing packed textures and
multi-view occlusion masks from calibrated source cameras. Native colors
are baked separately; no reserved photograph is used in this stage."""
import bpy,numpy as np,json
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-near-rail-1967';s=bpy.context.scene;deps=bpy.context.evaluated_depsgraph_get();Q=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');C=Q['C']
train=[65,67,73,77,79,81,84,87];reserves=[64,66,70,80,85,88]
names=[o.name for o in s.objects if o.name.startswith('1760 fixed supported hotel wall')]
assert len(names)==3
records={}
def w(p):return Vector((p[0],-p[2],p[1]))
def mapv(v):return np.array([v[0],v[2],-v[1]])
for name in names:
 ob=s.objects[name];v=np.array([mapv(ob.matrix_world@q.co)for q in ob.data.vertices]);assert len(v)==4
 U=v[1]-v[0];V=v[3]-v[0];width=np.linalg.norm(U);height=np.linalg.norm(V);N=np.cross(U,V);N/=np.linalg.norm(N);N*=np.sign((C[67]-v[0])@N)
 # High-resolution target atlas 14px/m; visibility at 2.5px/m with
 # conservative erosion in baking, physically correct target fixed UV.
 W,H=int(np.ceil(width*14)),int(np.ceil(height*14));cw,ch=int(np.ceil(width*1.7)),int(np.ceil(height*1.7))
 xx,yy=np.meshgrid((np.arange(cw)+.5)/cw,1-(np.arange(ch)+.5)/ch);P=(v[0]+xx[...,None]*U+yy[...,None]*V).reshape(-1,3)
 ms=[];stats={}
 for i in train:
  delta=C[i]-P;length=np.linalg.norm(delta,axis=1);face=(delta@N)/length
  ok=face>.14;vis=np.zeros(len(P),np.uint8)
  for j in np.where(ok)[0]:
   start=w(C[i]);d=(w(P[j])-start).normalized();h,l,no,ix,o,ma=s.ray_cast(deps,start,d,distance=float(length[j]+.55))
   if h and (o.name==name or o.name.startswith('1759 Oriental Hotel')) and abs((l-start).length-length[j])<.55:vis[j]=1
  ms.append(vis.reshape(ch,cw));stats[i]=int(vis.sum());print('VISIBLE',name,i,stats[i],flush=True)
 m=ob.data.materials[0];img=next(n.image for n in m.node_tree.nodes if n.type=='TEX_IMAGE');assert img.packed_file
 key=name.split('[')[1].split(']')[0].replace(', ','-')
 (O/f'hotel-corrected-wall-{key}-prior-native-private.png').write_bytes(img.packed_file.data)
 np.savez_compressed(O/f'hotel-corrected-wall-{key}-visibility-private.npz',masks=np.array(ms),vertices=v,normal=N,train=train,reserves=reserves,targetSize=[W,H],priorSize=list(img.size))
 records[key]={'name':name,'priorDimensions':list(img.size),'newDimensions':[W,H],'trainingViews':train,'reservedViews':reserves,'visibleCoarseSamples':stats,'faceAreaM2':float(width*height)}
(O/'hotel-corrected-wall-visibility-public.json').write_text(json.dumps({'limits':'Existing physical quads and true target-world source visibility. Prior atlas retained wherever new source agreement fails. All six reserve panoramas excluded from new color fit.','faces':records},indent=2))
