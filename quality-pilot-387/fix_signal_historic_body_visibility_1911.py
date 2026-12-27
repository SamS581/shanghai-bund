"""Second trial: split the actual obstructing original shell, then align only its observed frontage.
The previous candidate was rejected because a long unsplit body face hid the new windows.
"""
import bpy,bmesh,numpy as np,json
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';T=J/'signal-south-historic-body-atlas-1908';O=J/'signal-south-historic-body-refined-1911';O.mkdir(exist_ok=True)
R=json.load(open(T/'body-atlas-public.json'));P=np.array(R['centreXZ']);t=np.array(R['alongXZ']);n=np.array(R['facingXZ']);u0,u1,y0,y1=R['uvBounds']
old=bpy.data.objects['1757 Huarong photograph constrained structure'];m=old.data
def xyz(v):return np.array([v.x,v.z,-v.y])
def w(p):return Vector((p[0],-p[2],p[1]))
# Actual previous shell endpoints from visible ray hits 14/15, not a speculative offset.
a=np.array([245.95480346679688,674.5022583007812]);b=np.array([301.6468505859375,741.1727294921875]);ua=(a-P)@t;ub=(b-P)@t;na=(a-P)@n;nb=(b-P)@n
def shell(u):return na+(nb-na)*(u-ua)/(ub-ua)
bm=bmesh.new();bm.from_mesh(m);oldCount=len(bm.faces)
# Split the giant exterior shell and all associated trim where the new physical band starts/ends.
# BMesh splitting preserves material indices; no original face is merely hidden from a camera.
for u in [u0,u1]:
 p=P+t*u;geom=list(bm.verts)+list(bm.edges)+list(bm.faces)
 bmesh.ops.bisect_plane(bm,geom=geom,dist=.00002,plane_co=Vector((p[0],-p[1],0)),plane_no=Vector((t[0],-t[1],0)),clear_inner=False,clear_outer=False)
for y in [20.95,31.95]:
 geom=list(bm.verts)+list(bm.edges)+list(bm.faces);bmesh.ops.bisect_plane(bm,geom=geom,dist=.00002,plane_co=Vector((0,0,y)),plane_no=Vector((0,0,1)),clear_inner=False,clear_outer=False)
splitCount=len(bm.faces)
# Remove remaining prior generic front detail in the upper band after exact segmentation.
remove=[]
for f in bm.faces:
 X=np.array([xyz(v.co)for v in f.verts]);p=X.mean(0);u=(p[[0,2]]-P)@t;sd=(p[[0,2]]-P)@n
 if f.material_index in (1,3)and u0-.0001<u<u1+.0001 and 20.95-.0001<p[1]<31.95+.0001 and abs(sd-shell(u))<1.9:remove.append(f)
nr=len(remove)
if nr:bmesh.ops.delete(bm,geom=remove,context='FACES_ONLY')
# Keep original shell physically behind the new visible cladding/window openings, maintaining its depth.
# Transform only front vertices close to the actual obstructing wall line and below original roof.
shifted=0;peak=0.
for v in bm.verts:
 X=xyz(v.co);u=(X[[0,2]]-P)@t;sd=(X[[0,2]]-P)@n;source=shell(u)
 if u0-.001<=u<=u1+.001 and X[1]<=31.155 and abs(sd-source)<1.85:
  delta=source+.16
  X[[0,2]]-=delta*n;v.co=w(X);shifted+=1;peak=max(peak,abs(delta))
assert shifted>20 and peak<7.5
bm.to_mesh(m);bm.free();m.update();bpy.context.view_layer.update()
rep={'limits':'Second candidate only. Corrects hidden panels by splitting original long shell/trim along measured U bounds, moving source-constrained frontage behind physical new band. Does not claim unobserved shape exact.','previousFace14_15ShellEndpointsXZ':[a.tolist(),b.tolist()],'observedUBounds':[u0,u1],'originalFaces':oldCount,'afterSplitFaces':splitCount,'removedRemainingGenericFaces':nr,'shiftedVertices':shifted,'maxAdditionalShiftM':peak,'newOldMeshFaces':len(m.polygons)}
(O/'visibility-fix-public.json').write_text(json.dumps(rep,indent=2));print(json.dumps(rep),flush=True)
