"""Bounded physical visible deck height pilot based on independently supported
hidden ground plane. Geometry change applies to one existing deck mesh only;
smooth transition at patch edges, static anonymous foot placement re-audited."""
import bpy,numpy as np,json
from mathutils import Vector
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def build():
 D=json.load(open(R/'south-native-pavement-atlas-private.json'));center=np.asarray(D['center']);F=np.asarray(D['forward']);U=np.asarray(D['side']);plane=np.asarray(D['plane']);s=bpy.context.scene
 obj=bpy.data.objects['1792 connected graded photographic-pattern stone deck'];mesh=obj.data;V=np.array([tuple(obj.matrix_world@v.co)for v in mesh.vertices]);X=(V[:,:2]-center)@F;Y=(V[:,:2]-center)@U;Z0=(V[:,:2]-center)@plane[:2]+plane[2]
 # Full support inside the central source-derived patch, fade over an outer
 # 1.5 m strip. No sudden slab edge or modification of other route meshes.
 a=np.minimum(X-D['startAlong']+1.5,D['startAlong']+D['length']+1.5-X);b=D['width']/2+1.5-abs(Y);w=np.clip(np.minimum(a,b)/1.5,0,1);w=w*w*(3-2*w)
 # Preserve a small physical separation above the hidden navigation floor
 move=np.clip(V[:,2]-(Z0+.07),0,.72)*w;ids=np.flatnonzero(move>.002);assert len(ids)>100 and max(move)<.73
 def height(deps,xy,z):
  pos=Vector((xy[0],xy[1],z+3))
  for _ in range(60):
   ok,p,n,i,o,m=s.ray_cast(deps,pos,Vector((0,0,-1)),distance=15)
   if not ok:return None
   if o.name==obj.name and n.z>.55:return float(p.z)
   pos=p+Vector((0,0,-.015))
  return None
 def affected(x,y):
  dx=np.dot(np.array([x,y])-center,F);dy=np.dot(np.array([x,y])-center,U);return D['startAlong']-1.6<dx<D['startAlong']+D['length']+1.6 and abs(dy)<D['width']/2+1.6
 def feet(deps):
  out={}
  for inst in deps.object_instances:
   if not inst.parent or inst.object.type!='MESH':continue
   p=inst.parent;name=p.name
   if name not in bpy.data.objects or p.type!='EMPTY' or (p.animation_data and p.animation_data.action):continue
   if not affected(p.location.x,p.location.y):continue
   if not (name.startswith('2004 southern visible background visitor') or 'visitor' in name.lower() or 'HSRD' in name):continue
   z=min((inst.matrix_world@Vector(v)).z for v in inst.object.bound_box);out[name]=min(out.get(name,1e9),float(z))
  return out
 s.frame_set(85);bpy.context.view_layer.update();deps=bpy.context.evaluated_depsgraph_get();oldFeet=feet(deps);oldGround={}
 for n,z in oldFeet.items():
  p=bpy.data.objects[n];g=height(deps,p.location,z)
  if g is not None and abs(z-g)<.15:oldGround[n]=g
 # Audit actual local probes before and after, without changing hidden path.
 pts=[]
 for x in np.linspace(D['startAlong']+.4,D['startAlong']+D['length']-.4,30):
  for y in np.linspace(-D['width']/2+.4,D['width']/2-.4,18):
   xy=center+x*F+y*U;target=float((xy-center)@plane[:2]+plane[2]);old=height(deps,xy,target)
   if old is not None:pts.append((xy,target,old))
 assert len(pts)>300
 inv=obj.matrix_world.inverted()
 for i in ids:
  v=V[i].copy();v[2]-=move[i];mesh.vertices[int(i)].co=inv@Vector(v)
 mesh.update();bpy.context.view_layer.update();deps=bpy.context.evaluated_depsgraph_get();errors=[];prior=[]
 for xy,z,before in pts:
  after=height(deps,xy,z);assert after is not None,('visible deck occluded after correction',tuple(xy),float(z))
  errors.append(abs(after-z));prior.append(abs(before-z))
 edits={}
 for n,before in oldGround.items():
  p=bpy.data.objects[n];after=height(deps,p.location,oldFeet[n]);assert after is not None
  if abs(after-before)>.04:p.location.z+=after-before;edits[n]=after-before
 bpy.context.view_layer.update();deps=bpy.context.evaluated_depsgraph_get();afterFeet=feet(deps);res=[]
 for n in edits:
  p=bpy.data.objects[n];g=height(deps,p.location,afterFeet[n]);res.append(abs(afterFeet[n]-g));assert res[-1]<.16
 assert np.median(errors)<np.median(prior)*.5
 return dict(movedDeckVertices=len(ids),maximumLoweringM=float(max(move)),probeCount=len(pts),priorMedianRelativeGroundM=float(np.median(prior)),candidateMedianRelativeGroundM=float(np.median(errors)),staticGroundedVisitorCount=len(edits),maxStaticFootResidualM=max(res,default=0),limits='Local physical surface correction pilot against source-supported ground; not surveyed. Hidden navigation unchanged, actual independent renders required.')
