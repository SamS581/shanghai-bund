"""Diagnostic missing source-triangulated lantern on actual retaining-wall
receiver. Use the already reconstructed neighboring stone plinth/fixture as
a repeated-design visual prototype. Inferred closed masonry receiver, source
axis and diffuser height measured; no exact footing profile claim."""
import bpy,numpy as np,json,hashlib
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def build():
 fit=json.loads((R/'mid-right-lamp-native-fit-private.json').read_text());audit=json.loads((R/'mid-right-pier-receiver-actual-private.json').read_text());W=lambda p:np.array([p[0],-p[2],p[1]],np.float64)
 top,bottom=[W(fit['points'][k]) for k in ('top','bottom')];foot=W(fit['footOnPlinth']['position']);assert abs(top[2]-bottom[2]-.565)<.002
 s=bpy.context.scene;deps=bpy.context.evaluated_depsgraph_get();oldpole=bpy.data.objects['1743 D grounded pole-shade'];oldpier=bpy.data.objects['1743 D grounded pier']
 def world(o):return np.array([tuple(o.matrix_world@v.co)for v in o.data.vertices],np.float64)
 P,G=world(oldpole),world(oldpier);shadeMat=next(j for j,m in enumerate(oldpole.data.materials)if m and 'opal tapered shade' in m.name);vid=set(k for f in oldpole.data.polygons if f.material_index==shadeMat for k in f.vertices);S=P[list(vid)]
 lo,hi=S.min(0),S.max(0);axis=(lo+hi)/2;delta=top[:2]-axis[:2]
 floor=[]
 for dx in [-.75,-.5,-.25]:
  for dy in [-.5,0,.5]:
   loc=Vector((foot[0]+dx,foot[1]+dy,foot[2]+3));z=None
   for _ in range(25):
    ok,l,n,i,o,mat=s.ray_cast(deps,loc,Vector((0,0,-1)),distance=10)
    if not ok:break
    if n.z>.65 and 'upper path' in o.name.lower():z=float(l.z);break
    loc=l+Vector((0,0,-.015))
   assert z is not None, 'No landward pier/deck support'
   floor.append(z)
 assert np.ptp(floor)<.03
 # Stone receiver intersects actual retaining wall over both sides of axis;
 # model a continuous masonry body rather than a floating source shade.
 wall=[w for w in audit['walls'] if w['min'][1]<=foot[1]+.65 and w['max'][1]>=foot[1]-.65]
 assert len(wall)>=4
 wallX=np.median([(w['min'][0]+w['max'][0])*.5 for w in wall]);assert abs(wallX-foot[0])<.3
 floorZ=float(np.median(floor));glo,ghi=G.min(0),G.max(0);gz0=floorZ;gz1=foot[2]+.036
 assert .9<gz1-gz0<1.6
 G2=G.copy();G2[:,:2]+=delta;G2[:,2]=gz0+(G[:,2]-glo[2])/(ghi[2]-glo[2])*(gz1-gz0)
 P2=P.copy();P2[:,:2]+=delta;P0=P[:,2].min();scale=(bottom[2]-foot[2])/(lo[2]-P0);shadeScale=(top[2]-bottom[2])/(hi[2]-lo[2]);assert .65<scale<1.35 and .6<shadeScale<1.4
 P2[:,2]=np.where(P[:,2]<lo[2],foot[2]+(P[:,2]-P0)*scale,np.where(P[:,2]<=hi[2],bottom[2]+(P[:,2]-lo[2])*shadeScale,top[2]+P[:,2]-hi[2]))
 def copy_world(o,V,name):
  c=o.copy();c.data=o.data.copy();c.name=name;s.collection.objects.link(c);iv=c.matrix_world.inverted()
  c.data.vertices.foreach_set('co',np.array([tuple(iv@Vector(v))for v in V],np.float32).ravel());c.data.update();return c
 pier=copy_world(oldpier,G2,'2004 inferred connected right lamp stone plinth diagnostic');pole=copy_world(oldpole,P2,'2004 source right lantern diagnostic')
 # Reuse the already independently validated dusk shade appearance, mapped
 # to this fixture's measured diffuser vertical interval. Never change the
 # shared original or day/night appearance.
 luminous=False
 ref=bpy.data.objects['1743 C grounded pole-shade']
 refs=[m for m in ref.data.materials if m and m.name.startswith('2004 source luminous dusk shade')]
 if refs:
  lum=refs[0].copy();lum.name='2004 right source luminous dusk shade'
  for node in lum.node_tree.nodes:
   if node.type=='MAP_RANGE':
    node.inputs['From Min'].default_value=float(bottom[2]);node.inputs['From Max'].default_value=float(top[2])
  pole.data.materials[shadeMat]=lum;luminous=True

 # Closed bounded receiver below the paving, overlapping physical wall. Inset
 # from copied pier edges so no duplicate top surface or exposed upper lip.
 gmin,gmax=G2.min(0),G2.max(0);x0=gmin[0]+.13;x1=gmax[0]-.13;y0=gmin[1]+.13;y1=gmax[1]-.13
 assert x0<wallX<x1 and x0<foot[0]-.25
 z0=max(min(w['min'][2] for w in wall),floorZ-3.0);z1=floorZ+.04
 V=[(x,y,z) for z in [z0,z1] for x,y in [(x0,y0),(x1,y0),(x1,y1),(x0,y1)]];F=[(3,2,1,0),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]
 me=bpy.data.meshes.new('2004 inferred stone receiver mesh');me.from_pydata(V,[],F);me.update();o=bpy.data.objects.new('2004 right plinth continuous masonry receiver diagnostic',me);s.collection.objects.link(o);me.materials.append(bpy.data.materials['1651 inferred retaining wall pale granite'])
 bpy.context.view_layer.update()
 cs=np.array([W(p) for p in np.load(R.parent/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'][52:70]])[:,:2]
 clearance=min(np.linalg.norm(foot[:2]-q) for q in cs);assert clearance>2.5
 SH=lambda v,f:hashlib.sha256(np.asarray(v,dtype='<f4').tobytes()+np.asarray(f,dtype='<i4').tobytes()).hexdigest()
 return dict(luminousDuskShade=luminous,groundSupportRays=len(floor),supportRangeM=float(np.ptp(floor)),retainingWallFaces=len(wall),pierHeightM=float(gz1-gz0),shadeHeightM=float(top[2]-bottom[2]),routeSampleClearanceM=float(clearance),poleGeometrySHA256=SH(world(pole),[v for f in pole.data.polygons for v in f.vertices]),pierGeometrySHA256=SH(world(pier),[v for f in pier.data.polygons for v in f.vertices]),receiverGeometrySHA256=SH(V,[v for f in F for v in f]),limits='Diagnostic visual geometry, source axis and diffuser supported by photographs, repeated nearby pier prototype and buried support modeled. No new lights or old guard/deck changes; inspect actual reserve and walking views before selecting.')
if __name__=='__main__':
 report=build();print(json.dumps(report),flush=True);(R/'mid-right-lamp-pier-trial-public.json').write_text(json.dumps(report,indent=2))
