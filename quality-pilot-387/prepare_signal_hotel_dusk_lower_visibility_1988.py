"""Visibility of the connected lower hotel planes from calibrated current
native panorama training cameras. No reserved photo enters the bake.
"""
import bpy,numpy as np,json
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-near-rail-1967';s=bpy.context.scene;deps=bpy.context.evaluated_depsgraph_get();Q=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');C=Q['C']
train=[65,67,73,77,79,81,84,87];reserves=[64,66,70,80,85,88];records={}
def w(p):return Vector((p[0],-p[2],p[1]))
for key in ['9-10','10-11','11-0']:
 q=np.load(O/f'hotel-lower-plane-{key}-private.npz');v=q['vertices'];N=q['normal'];U=v[1]-v[0];V=v[3]-v[0];width=np.linalg.norm(U);height=np.linalg.norm(V);N*=np.sign((C[67]-v[0])@N)
 W,H=int(np.ceil(width*14)),int(np.ceil(height*14));cw,ch=int(np.ceil(width*2)),int(np.ceil(height*2));xx,yy=np.meshgrid((np.arange(cw)+.5)/cw,1-(np.arange(ch)+.5)/ch);P=(v[0]+xx[...,None]*U+yy[...,None]*V).reshape(-1,3);ms=[];stats={}
 for i in train:
  d=C[i]-P;length=np.linalg.norm(d,axis=1);ok=(d@N)/length>.14;vis=np.zeros(len(P),np.uint8)
  for j in np.where(ok)[0]:
   start=w(C[i]);direction=(w(P[j])-start).normalized();h,l,no,ix,o,ma=s.ray_cast(deps,start,direction,distance=float(length[j]+.55))
   if h and o.name.startswith('1759 Oriental Hotel') and abs((l-start).length-length[j])<.55:vis[j]=1
  ms.append(vis.reshape(ch,cw));stats[i]=int(vis.sum());print('VISIBLE',key,i,stats[i],flush=True)
 np.savez_compressed(O/f'hotel-dusk-lower-{key}-visibility-private.npz',masks=np.array(ms),vertices=v,normal=N,train=train,reserves=reserves,targetSize=[W,H])
 records[key]={'atlasDimensions':[W,H],'trainingViews':train,'reservedViews':reserves,'visibleCoarseSamples':stats,'faceAreaM2':float(width*height)}
(O/'hotel-dusk-lower-visibility-public.json').write_text(json.dumps({'limits':'Visibility from actual calibrated training source positions to existing connected physical lower hotel facade; synthetic tree volumes conservatively exclude some rays. All six reserve photographs excluded.','faces':records},indent=2))
