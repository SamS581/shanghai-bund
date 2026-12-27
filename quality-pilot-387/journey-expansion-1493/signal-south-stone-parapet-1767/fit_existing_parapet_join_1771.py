"""Read-only match of new measured wall to existing raised floor edge (terrain ray sampling)."""
import bpy,numpy as np,json
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-south-stone-parapet-1767';d=json.load(open(O/'parapet-segment-fit-public.json'));a=np.array(d['anchorXYZ']);sl=d['slopeXperZ'];gr=d['gradeYperZ'];H=d['heightM'];s=bpy.context.scene;dg=bpy.context.evaluated_depsgraph_get();n=np.array([1.,-sl]);n/=np.linalg.norm(n)
rows=[]
ob=bpy.data.objects['1656 upper path scoped to fitted landward edge'];inv=ob.matrix_world.inverted();vdir=inv.to_3x3()@Vector((0,0,-1))
def hit(xz):
 h,p,n0,ix=ob.ray_cast(inv@Vector((xz[0],-xz[1],10.)),vdir,distance=30.);return (ob.name,float((ob.matrix_world@p).z))if h else (None,None)
for z in np.linspace(565.,572.55,25):
 q=a+np.array([sl*(z-a[2]),gr*(z-a[2]),z-a[2]]);base=q[1]-H;X=q[[0,2]]
 # existing deck edge strictly observable from vertical ray, not inferred interpolation
 prev=0.;edge=None
 for v in np.arange(0,12.01,.2):
  n0,y=hit(X+n*v)
  if n0=='1656 upper path scoped to fitted landward edge':
   lo,hi=prev,v
   for k in range(7):
    m=(lo+hi)/2;name,h=hit(X+n*m)
    if name=='1656 upper path scoped to fitted landward edge':hi=m
    else:lo=m
   edge=hi;name,y=hit(X+n*(edge+.03));assert name=='1656 upper path scoped to fitted landward edge';break
  prev=v
 if edge is None:rows.append({'wallZ':float(z),'status':'not found'});continue
 E=X+n*(edge+.03);rows.append({'wallTopXYZ':q.tolist(),'wallBaseY':base,'oldEdgeOffsetM':float(edge),'oldJoinXZ':E.tolist(),'oldDeckY':float(y),'heightDifferenceM':float(y-base),'status':'found'})
(O/'parapet-join-private.json').write_text(json.dumps(rows,indent=2));print('joins',len([q for q in rows if q['status']=='found']),'of',len(rows));print(json.dumps(rows[::4],indent=2))
