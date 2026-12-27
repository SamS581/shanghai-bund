"""Read-only local wall line/terrain/guard audit; no route mutation."""
import bpy,numpy as np,json
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-south-stone-parapet-1767';d=json.load(open(O/'parapet-segment-fit-public.json'));a=np.array(d['anchorXYZ']);sl=d['slopeXperZ'];gr=d['gradeYperZ'];H=d['heightM'];s=bpy.context.scene;dg=bpy.context.evaluated_depsgraph_get()
axis=np.array([sl,1.]);axis/=np.linalg.norm(axis);n=np.array([axis[1],-axis[0]]) # positive x approximate walkway side
rows=[]
for dz in np.linspace(-7.5,0,16):
 q=a+np.array([sl*dz,gr*dz,dz]);b=q.copy();b[1]-=H
 row={'wallTopXYZ':q.tolist(),'wallBaseY':float(b[1]),'samples':[]}
 for off in [-2,-1,-.4,0,.4,1,2,3,4,5]:
  XZ=q[[0,2]]+n*off;hit,p,normal,idx,ob,m=s.ray_cast(dg,Vector((XZ[0],-XZ[1],10.)),Vector((0,0,-1)),distance=30.)
  row['samples'].append({'offsetM':off,'worldXZ':XZ.tolist(),'object':ob.name if hit else None,'y':float(p.z)if hit else None})
 rows.append(row)
# Audit all near vertices of the existing mesh, not deletion.
ob=bpy.data.objects.get('1651 retaining edges and inferred non-notch guard');assert ob
V=np.array([tuple(ob.matrix_world@q.co)for q in ob.data.vertices])[:,[0,2,1]];V[:,2]*=-1
mask=(V[:,2]>561)&(V[:,2]<576)&(V[:,0]>207)&(V[:,0]<230)&(V[:,1]>-3)&(V[:,1]<3)
out={'rows':rows,'guardName':ob.name,'guardTotalFaces':len(ob.data.polygons),'guardNearbyVertices':int(mask.sum()),'guardNearbyBoundsXYZ':[V[mask].min(0).tolist(),V[mask].max(0).tolist()]if mask.any()else None}
(O/'parapet-corridor-audit-private.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
