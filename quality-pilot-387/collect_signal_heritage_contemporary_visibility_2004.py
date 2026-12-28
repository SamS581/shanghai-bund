"""Ray-checked, group-bounded source visibility for the 2026 historic facades.
No source pixels on unmatched geometry, sky, foreground vegetation or crowds."""
import bpy,numpy as np,json
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';P=R/'heritage-night-public-references';D=json.load(open(P/'hsbc-customs-contemporary-fit-private.json'));C=np.array(D['position']);Q=np.array(D['frame']);w,h=D['sourceResolution'];f=D['parameters'][3]
s=bpy.context.scene;bpy.context.view_layer.update();deps=bpy.context.evaluated_depsgraph_get();bounds={
 'hsbc':('landmark 178407325',[(116,266),(130,263),(140,259),(132,249),(134,239),(178,239),(182,254),(199,263),(246,273),(257,281),(257,323),(190,329),(159,329),(116,315)]),
 'customs':('landmark 178407318',[(262,240),(277,233),(301,232),(319,239),(334,253),(338,274),(338,317),(329,327),(270,328),(263,315)])}
out={};masks={};Y,X=np.mgrid[:h,:w]
for key,(prefix,pts)in bounds.items():
 m=np.zeros((h,w),bool)
 for (xa,ya),(xb,yb) in zip(pts,pts[1:]+pts[:1]):
  if ya==yb:continue
  m^=((ya>Y)!=(yb>Y))&(X<(xb-xa)*(Y-ya)/(yb-ya)+xa)
 visible=np.zeros((h,w),np.uint8);actors={}
 for y,x in zip(*np.nonzero(m)):
  ray=Q@np.array([(x+.5-w/2)/f,(h/2-y-.5)/f,1.]);ray/=np.linalg.norm(ray);ok,p,n,idx,obj,ma=s.ray_cast(deps,Vector(C),Vector(ray),distance=2400)
  if not ok or not obj.name.startswith(prefix) or obj.type!='MESH':continue
  if 'part 617' in obj.name or 'part 623' in obj.name or 'flag' in obj.name:continue
  if abs(n.z)>.65 or n.dot(Vector(-ray))<.2:continue
  visible[y,x]=255;actors[obj.name]=actors.get(obj.name,0)+1
 # Use a conservative feathered visibility/semantic mask, no broad extrapolation.
 masks[key]=visible
 out[key]={'sourceSupportedPixels':int((visible>0).sum()),'objects':actors}
 print(key,out[key]['sourceSupportedPixels'],len(actors),flush=True)
np.savez_compressed(P/'heritage-2026-facades-masks-private.npz',**masks)
(P/'heritage-2026-facades-visibility-private.json').write_text(json.dumps(out,indent=2))
