"""Check the measured wall chain against the existing deck using object-local rays."""
import bpy,json,numpy as np
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';A=J/'signal-south-stone-parapet-1767';D=J/'signal-middle-parapet-1780';O=J/'signal-connected-parapet-1783';O.mkdir(exist_ok=True)
old=json.load(open(A/'parapet-join-private.json'));fit=json.load(open(D/'joint-middle-wall-public.json'));P=np.asarray(fit['wallTopXYZ']);Q=np.asarray(fit['wallBaseXYZ']);oldTop=np.asarray([a['wallTopXYZ']for a in old]);oldBase=np.asarray([a['wallBaseY']for a in old]);T=np.vstack([oldTop,P]);Z=T[:,2];H=np.r_[oldBase,Q[:,1]]
# existing geometry, not a scene ray that could hit sidewalk or street below
ob=bpy.data.objects['1656 upper path scoped to fitted landward edge'];inv=ob.matrix_world.inverted();vdir=inv.to_3x3()@Vector((0,0,-1))
def hit(xz):
 h,p,n,ix=ob.ray_cast(inv@Vector((xz[0],-xz[1],10.)),vdir,distance=30.);return float((ob.matrix_world@p).z)if h else None
# deterministic 0.35 m longitudinal sampling with a continuous piecewise linear fitted path
zs=np.linspace(Z.min(),Z.max(),int(np.ceil((Z.max()-Z.min())/.35))+1);rows=[]
def top(z):return np.array([np.interp(z,Z,T[:,0]),np.interp(z,Z,T[:,1]),z])
for z in zs:
 p=top(z);a=top(max(Z.min(),z-.25));b=top(min(Z.max(),z+.25));u=b[[0,2]]-a[[0,2]];u/=np.linalg.norm(u);n=np.array([u[1],-u[0]]);X=p[[0,2]];base=float(np.interp(z,Z,H));prev=0;edge=None;Y=None
 for off in np.arange(0,15.01,.20):
  r=hit(X+n*off)
  if r is not None:
   lo,hi=prev,off
   for _ in range(7):
    mid=(lo+hi)/2
    if hit(X+n*mid)is None:lo=mid
    else:hi=mid
   edge=float(hi);Y=hit(X+n*(edge+.03));break
  prev=off
 if edge is None or Y is None:rows.append({'wallZ':float(z),'status':'missing'});continue
 E=X+n*(edge+.03);rows.append({'status':'found','wallTopXYZ':p.tolist(),'wallBaseY':base,'normalXZ':n.tolist(),'oldEdgeOffsetM':edge,'oldJoinXZ':E.tolist(),'oldDeckY':Y,'heightDifferenceM':Y-base})
good=[q for q in rows if q['status']=='found'];out={'limits':'Read-only local raycast to actual preexisting deck, not inferred route geometry. Joined first 13m section and 43m conditional middle wall. Some old deck heights may disagree; no navigation change.','stations':len(rows),'found':len(good),'offsetRangeM':[min(q['oldEdgeOffsetM']for q in good),max(q['oldEdgeOffsetM']for q in good)],'heightDifferenceRangeM':[min(q['heightDifferenceM']for q in good),max(q['heightDifferenceM']for q in good)]}
(O/'connected-join-private.json').write_text(json.dumps(rows,indent=2));(O/'connected-join-public.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
