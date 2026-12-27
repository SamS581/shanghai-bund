"""Construct three physically located upper glass/stone wall atlas planes
between the actual triangulated cornice/roof eaves. Facade is a bounded
inset approximation, not a measured individual window relief.
Verify source ray visibility and physical underlying support."""
import bpy,numpy as np,json
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-near-rail-1967';s=bpy.context.scene;deps=bpy.context.evaluated_depsgraph_get();Q=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');C=Q['C'];roof=np.array(json.load(open(O/'hotel-roof-corners-private.json'))['fittedRoofCornersMap']);corn=np.array(json.load(open(O/'hotel-cornice-top-corners-private.json'))['fittedCorniceCornersMap']);hy=float(np.median(roof[:,1]));ly=float(np.median(corn[:,1]));p=np.load(O/'hotel-roof-anchored-hotel-physical-private.npz')['newVertices'];center=np.mean(p[:,[0,1]],axis=0)*[1,-1]
bottom=corn.copy();top=roof.copy()
for arr,dist,y in [(bottom,1.0,ly+.15),(top,.85,hy-.16)]:
 for i in range(4):
  u=center-arr[i,[0,2]];u/=np.linalg.norm(u);arr[i,0]+=u[0]*dist;arr[i,2]+=u[1]*dist;arr[i,1]=y
def w(x):return Vector((x[0],-x[2],x[1]))
train=[65,67,73,77,79,81,84,87];reserves=[64,66,70,80,85,88];records={}
for k in range(3):
 v=np.array([bottom[k],bottom[k+1],top[k+1],top[k]]);U=v[1]-v[0];V=v[3]-v[0];N=np.cross(U,V);N/=np.linalg.norm(N);N*=np.sign((C[67]-v[0])@N)
 width=(np.linalg.norm(v[1]-v[0])+np.linalg.norm(v[2]-v[3]))/2;height=(np.linalg.norm(v[3]-v[0])+np.linalg.norm(v[2]-v[1]))/2;W,H=int(np.ceil(width*15)),int(np.ceil(height*15));cw,ch=int(np.ceil(width*2)),int(np.ceil(height*2));x,y=np.meshgrid((np.arange(cw)+.5)/cw,1-(np.arange(ch)+.5)/ch)
 P=((1-x)[...,None]*(1-y)[...,None]*v[0]+x[...,None]*(1-y)[...,None]*v[1]+x[...,None]*y[...,None]*v[2]+(1-x)[...,None]*y[...,None]*v[3]).reshape(-1,3)
 ms=[];counts={}
 for i in train:
  d=C[i]-P;length=np.linalg.norm(d,axis=1);face=(d@N)/length;mask=np.zeros(len(P),np.uint8)
  for j in np.where(face>.14)[0]:
   start=w(C[i]);ray=(w(P[j])-start).normalized();h,l,no,ix,o,ma=s.ray_cast(deps,start,ray,distance=float(length[j]+1.7))
   if not h:continue
   if o.name.startswith('1759 Oriental Hotel') and abs((l-start).length-length[j])<1.7:mask[j]=1
  ms.append(mask.reshape(ch,cw));counts[i]=int(mask.sum())
 key=f'crown-{k}';np.savez_compressed(O/f'hotel-crown-{key}-visibility-private.npz',masks=np.array(ms),vertices=v,normal=N,train=train,reserves=reserves,targetSize=[W,H]);records[key]={'estimatedInsetM':[1.0,.85],'atlasDimensions':[W,H],'coarseSupportedSamples':counts};print(key,records[key],flush=True)
(O/'hotel-crown-visibility-public.json').write_text(json.dumps({'limits':'Actual triangulated cornice/roof eaves bound inset upper facade planes. Inset distances explicitly inferred; underlying physical hotel surfaces within 1.7m required for source sample visibility. No actual color fit yet.','faces':records},indent=2))
