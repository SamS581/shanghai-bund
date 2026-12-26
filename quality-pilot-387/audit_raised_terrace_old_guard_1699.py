"""Quantify physically incompatible legacy modeled guard in exact raised bay."""
import bpy,numpy as np,json
from pathlib import Path
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';A=J/'signal-east-bank-rail-extension-candidate';O=J/'signal-raised-terrace-1697'
r=json.load(open(A/'raised-terrace-rail-and-landing-public.json'));p=np.array(r['farRail']['chosenEndpointsXZ']);d=(p[1]-p[0])/np.linalg.norm(p[1]-p[0]);n=np.array([-d[1],d[0]]) # inward, towards near rail
print('inward dot',n@(np.array(r['nearRail']['chosenEndpointsXZ'])[0]-p[0]),flush=True)
out=[]
for o in bpy.context.scene.objects:
 if o.type!='MESH' or o.hide_render:continue
 if not any(x in o.name.lower()for x in ['guard','rail','retaining edge','curb']):continue
 V=np.array([tuple(o.matrix_world@v.co)for v in o.data.vertices]);V=V[:,[0,2,1]];V[:,2]*=-1
 if len(V)==0:continue
 xz=V[:,[0,2]];q=xz-p[0];t=q@d;lat=q@n
 sel=(t>-.5)&(t<6.9)&(lat>-6.5)&(lat<3.)&(V[:,1]>-3.15)&(V[:,1]<-.7)
 if sel.sum():
  vals=[]
  for f in o.data.polygons:
   v=V[np.array(f.vertices)].mean(axis=0);dt=(v[[0,2]]-p[0])@d;dl=(v[[0,2]]-p[0])@n
   if -.5<dt<6.9 and -6.5<dl<3 and -3.15<v[1]<-.7:vals.append((f.material_index,dt,dl,v[1]))
  a=np.array(vals)
  t0={'object':o.name,'materials':[m.name if m else None for m in o.data.materials],'overlapVertices':int(sel.sum()),'centroidCount':len(a)}
  if len(a):t0['byMaterial']=[{'id':int(k),'count':int((a[:,0]==k).sum()),'tRange':np.min(a[a[:,0]==k,1]).item(),'tMax':np.max(a[a[:,0]==k,1]).item(),'lateralRange':np.min(a[a[:,0]==k,2]).item(),'lateralMax':np.max(a[a[:,0]==k,2]).item(),'medianY':np.median(a[a[:,0]==k,3]).item()}for k in np.unique(a[:,0])]
  out.append(t0)
(O/'old-guard-overlap-public.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
