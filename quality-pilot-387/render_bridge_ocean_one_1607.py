"""Actual Dongchang bridge candidate with known Ocean One footprints and
provisional heights/architectural repeating balcony geometry, plus scoped
legacy source cleanup. No as-built height/facade or route certification."""
import bpy,math,json,numpy as np,time,sys
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';src=(p/'render_bridge_source_cleanup_1597.py').read_text();exec(compile(src.split('bpy.context.view_layer.update();dg=')[0],'bridge_cleanup_1597','exec'));J=p/'journey-expansion-1493';D2=J/'dongchang-ocean-one-candidate';O=D2/'actual-1607';O.mkdir(exist_ok=True);a=json.load(open(D2/'ocean-one-four-towers-public.json'));A=np.load(D2/'ocean-one-four-towers-candidate.npz')
exact=[]
for q in a['towers']:
 way=q['osmWay'];ov=q['overtureBuildingID'];names=[f'solid east context {way}',f'solid east context ovt-{ov}',f'solid building {way}',f'solid building ovt-{ov}',f'solid building {ov}']
 for n in names:
  o0=bpy.data.objects.get(n)
  if o0:o0.hide_render=True;exact.append(n)
# Remove exact-footprint old low blocks from broad combined 1512 context
# using conservative all-three-vertex footprint+1.2m gate. Rebuild only
# runtime mesh; saved original remains unchanged.
B0=np.load(J/'elevated-city-1506/elevated-buildings-1510-mesh.npz');V0=B0['V'];F0=B0['F'];M0=B0['M'];remove=np.zeros(len(F0),bool);XZ0=V0[:,[0,2]]
def inside_buffer(points,poly,buffer=1.2):
 x,y=points.T;inside=np.zeros(len(points),bool);dist=np.full(len(points),float('inf'))
 for a0,b0 in zip(poly,np.roll(poly,-1,axis=0)):
  dx=b0-a0;tt=np.clip(((points-a0)*dx).sum(1)/max((dx*dx).sum(),1e-10),0,1);dist=np.minimum(dist,np.linalg.norm(points-a0-tt[:,None]*dx,axis=1));inside^=((a0[1]>y)!=(b0[1]>y))&(x<(b0[0]-a0[0])*(y-a0[1])/(b0[1]-a0[1]+1e-12)+a0[0])
 return inside|(dist<=buffer)
footprintRemovals=[]
for q in a['towers']:
 poly=np.array(q['footprintXZ']);sel=(XZ0>=poly.min(0)-1.3).all(1)&(XZ0<=poly.max(0)+1.3).all(1)&(V0[:,1]<50);ii=np.where(sel)[0];mask=np.zeros(len(V0),bool);mask[ii]=inside_buffer(XZ0[ii],poly);r=mask[F0].all(1);remove|=r;footprintRemovals.append([q['osmWay'],int(r.sum())])
if remove.any():
 # material slots exactly reused before deleting mesh object.
 old=bo;oldmesh=old.data;newmats=list(oldmesh.materials);bpy.data.objects.remove(old,do_unlink=True);bpy.data.meshes.remove(oldmesh);bo=import_mesh({'V':V0,'F':F0[~remove],'M':M0[~remove]},'1607 broad city exact four low volumes removed',newmats,True)
mats=[]
for q in a['materials']:
 m=basic('1607 Ocean One '+q['name'],q['rgb'],q['roughness'],q.get('metallic',0));mats.append(m)
V=A['vertices'];F=A['triangles'];M=A['material_ids'];Vxyz=np.stack([V[:,0],-V[:,2],V[:,1]],1).astype('f4');F=F.astype('i4');me=bpy.data.meshes.new('1607 Ocean One four source-informed candidate towers');me.vertices.add(len(V));me.vertices.foreach_set('co',Vxyz.ravel());me.loops.add(F.size);me.loops.foreach_set('vertex_index',F.ravel());me.polygons.add(len(F));me.polygons.foreach_set('loop_start',np.arange(len(F),dtype='i4')*3);me.polygons.foreach_set('loop_total',np.full(len(F),3,'i4'));me.update(calc_edges=False)
for m in mats:me.materials.append(m)
me.polygons.foreach_set('material_index',M.astype('i4'));o0=bpy.data.objects.new(me.name,me);s.collection.objects.link(o0)
# Actual floor support audit excluding render-hidden objects from viewport.
for obj in bpy.context.scene.objects:
 if obj.hide_render:
  try:obj.hide_set(True)
  except RuntimeError:pass
bpy.context.view_layer.update();dg=bpy.context.evaluated_depsgraph_get();checks=[]
for st in np.linspace(5,ST[-1]-5,17):
 c=world(path(st)+[0,1.65,0]);hit,pt,nn,idx,obj,_=s.ray_cast(dg,c,Vector((0,0,-1)),distance=2.2);checks.append({'stationM':float(st),'visibleFloorFirstHit':obj.name if hit else 'no-hit'})
rep={'hiddenLegacySourceObjects':hidden,'oldExactContextObjects':exact,'lowMergedFacesRemovedByFootprint':footprintRemovals,'physicalLegacyMaterials':generic,'candidateOceanTriangles':len(F),'sceneSupport':checks,'limits':'Candidate four mapped residential towers with inferred heights and balcony repeat, not exact building survey. Floor ray observations no access proof; previous known roof/stair overlaps unresolved.'};(O/'audit-1607-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
rows=[];cases={'northbound-from-stairs-day':304.,'northbound-bridge-mid-day':255.};keys=sys.argv[sys.argv.index('--')+1:]if '--'in sys.argv else list(cases)
for key in keys:
 st=cases[key];C0=path(st)+[0,1.65,0];fw=path(max(0,st-13))-path(st);fw[1]-=.12;fw/=np.linalg.norm(fw);cam=s.camera;cam.location=world(C0);cam.rotation_euler=world(fw).to_track_quat('-Z','Y').to_euler();cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.lens=24.;cam.data.shift_x=cam.data.shift_y=0.;s.render.filepath=str(O/(key+'.png'));t=time.time();bpy.ops.render.render(write_still=True);rows.append({'case':key,'stationM':st,'actualRender':True,'seconds':time.time()-t});rep['renderRows']=rows;(O/'audit-1607-public.json').write_text(json.dumps(rep,indent=2));print(rows[-1],flush=True)
