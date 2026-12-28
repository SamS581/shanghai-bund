"""Audit existing model geometric relief relative to the front wall atlas
plane. Identify surface vertices and material classes before changing any
physical element."""
import bpy,numpy as np,json,collections
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';q=np.load(R/'asia-club-wall0-relief-warp-private.npz');p=q['origin'];du=q['du'];dv=q['dv'];n=q['normal'];o=bpy.context.scene.objects['1651 Asia and Club licensed reference geometry'];m=o.data;M=np.asarray(o.matrix_world,float)
V=np.array([v.co[:]for v in m.vertices]);W=V@M[:3,:3].T+M[:3,3];rel=W-p;u=rel@du/(du@du);v=rel@dv/(dv@dv);depth=rel@n;inwall=(u>.28)&(u<.75)&(v>.52)&(v<.98);ids=[]
for poly in m.polygons:
 if any(inwall[k]for k in poly.vertices):
  name=m.materials[poly.material_index].name if m.materials[poly.material_index]else 'none';z=depth[list(poly.vertices)];ids.append((name,float(np.median(z))))
print('center UV vertices',int(inwall.sum()),'depth percentiles',np.percentile(depth[inwall],[0,10,25,50,75,90,100]).tolist()if inwall.any()else [])
d={}
for name in sorted(set(x[0]for x in ids)):
 a=[x[1]for x in ids if x[0]==name];d[name]={'polygons':len(a),'depthPercentilesM':np.percentile(a,[0,25,50,75,100]).tolist()}
 print(name,d[name],flush=True)
(R/'asia-club-wall0-existing-relief-audit-public.json').write_text(json.dumps({'limits':'Actual modeled vertex audit, no geometry changed. Signed depths relative to front atlas plane.','centralRegionVertices':int(inwall.sum()),'depthPercentilesM':np.percentile(depth[inwall],[0,10,25,50,75,90,100]).tolist()if inwall.any()else [],'materials':d},indent=2))
np.savez_compressed(R/'asia-club-existing-relief-geometry-private.npz',world=W,u=u,v=v,depth=depth)
