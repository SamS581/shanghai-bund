"""Actual east-bank candidate with eight named mapped residential
tower footprints and independently source-informed facade geometry.
No claims of detailed as-built tower heights or public passage access.
Candidate only; existing selected shore preserved."""
import bpy,math,json,numpy as np,time,sys
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';src=(p/'render_bridge_source_cleanup_1597.py').read_text();exec(compile(src.split('bpy.context.view_layer.update();dg=')[0],'bridge_cleanup_1597','exec'))
J=p/'journey-expansion-1493';O=J/'dongchang-named-residences-1616';O.mkdir(exist_ok=True)
groups=[]
for dirn,report,npz,key in [('dongchang-ocean-one-candidate','ocean-one-four-towers-public.json','ocean-one-four-towers-candidate.npz','Ocean One'),('dongchang-tomson-riviera-candidate','tomson-riviera-four-towers-public.json','tomson-riviera-four-towers-unselected.npz','Tomson Riviera')]:
 d=J/dirn;a=json.load(open(d/report));groups.append((key,a,d/npz))
exact=[]
for key,a,_ in groups:
 for q in a['towers']:
  way=q['osmWay'];ov=q['overtureBuildingID'];ids=[way,ov,'ovt-'+ov]
  if q.get('relation'):ids += [q['relation'],'relation-'+q['relation']]
  for w0 in ids:
   for pref in ('solid east context ','solid building '):
    o=bpy.data.objects.get(pref+w0)
    if o:o.hide_render=True;exact.append(o.name)
# Only old low-volume combined-city triangles inside each exact named
# outline (conservative all vertices gate; no anonymous surroundings).
B0=np.load(J/'elevated-city-1506/elevated-buildings-1510-mesh.npz');V0=B0['V'];F0=B0['F'];M0=B0['M'];remove=np.zeros(len(F0),bool);XZ0=V0[:,[0,2]]
def inside_buffer(points,poly,buffer=1.2):
 x,y=points.T;inside=np.zeros(len(points),bool);dist=np.full(len(points),float('inf'))
 for a,b in zip(poly,np.roll(poly,-1,axis=0)):
  dx=b-a;tt=np.clip(((points-a)*dx).sum(1)/max((dx*dx).sum(),1e-10),0,1);dist=np.minimum(dist,np.linalg.norm(points-a-tt[:,None]*dx,axis=1));inside^=((a[1]>y)!=(b[1]>y))&(x<(b[0]-a[0])*(y-a[1])/(b[1]-a[1]+1e-12)+a[0])
 return inside|(dist<=buffer)
footprintRemovals=[]
for key,a,_ in groups:
 for q in a['towers']:
  poly=np.array(q.get('footprintXZ',q.get('exactMappedOuterFootprintXZ')))
  sel=(XZ0>=poly.min(0)-1.3).all(1)&(XZ0<=poly.max(0)+1.3).all(1)&(V0[:,1]<50)
  ii=np.where(sel)[0];mask=np.zeros(len(V0),bool);mask[ii]=inside_buffer(XZ0[ii],poly);r=mask[F0].all(1);remove|=r;footprintRemovals.append({'group':key,'osmWay':q['osmWay'],'oldLowTriangleCount':int(r.sum())})
if remove.any():
 old=bo;oldmesh=old.data;newmats=list(oldmesh.materials);bpy.data.objects.remove(old,do_unlink=True);bpy.data.meshes.remove(oldmesh);bo=import_mesh({'V':V0,'F':F0[~remove],'M':M0[~remove]},'1616 broad city exact eight low volumes removed',newmats,True)
del B0,V0,F0,M0,XZ0,remove
newobjects=[]
for key,a,npz in groups:
 A=np.load(npz);mats=[basic('1616 '+key+' '+q['name'],q['rgb'],q['roughness'],q.get('metallic',0)) for q in a['materials']]
 V=A['vertices'];F=A['triangles'].astype('i4');M=A['material_ids'].astype('i4');Vxyz=np.stack([V[:,0],-V[:,2],V[:,1]],1).astype('f4')
 me=bpy.data.meshes.new('1616 '+key+' four source-informed towers');me.vertices.add(len(V));me.vertices.foreach_set('co',Vxyz.ravel());me.loops.add(F.size);me.loops.foreach_set('vertex_index',F.ravel());me.polygons.add(len(F));me.polygons.foreach_set('loop_start',np.arange(len(F),dtype='i4')*3);me.polygons.foreach_set('loop_total',np.full(len(F),3,'i4'));me.update(calc_edges=False)
 for m in mats:me.materials.append(m)
 me.polygons.foreach_set('material_index',M);o=bpy.data.objects.new(me.name,me);s.collection.objects.link(o);newobjects.append({'name':o.name,'triangles':len(F),'vertices':len(V)});del V,F,M,Vxyz,A
for obj in bpy.context.scene.objects:
 if obj.hide_render:
  try:obj.hide_set(True)
  except RuntimeError:pass
bpy.context.view_layer.update();dg=bpy.context.evaluated_depsgraph_get();checks=[]
for st in np.linspace(5,ST[-1]-5,17):
 c=world(path(st)+[0,1.65,0]);hit,pt,nn,idx,obj,_=s.ray_cast(dg,c,Vector((0,0,-1)),distance=2.2);checks.append({'stationM':float(st),'visibleFloorFirstHit':obj.name if hit else 'no-hit'})
rep={'hiddenLegacySourceObjects':hidden,'oldExactContextObjects':exact,'lowMergedFacesRemovedByFootprint':footprintRemovals,'physicalLegacyMaterials':generic,'newCandidates':newobjects,'sceneSupport':checks,'limits':'Candidate eight identifiable mapped residential towers with estimated individual heights and balcony geometry. No unrelated ancillary building removed, no real route or as-built certification.'};(O/'audit-1616-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
rows=[];cases={'northbound-from-stairs-day':304.,'northbound-bridge-mid-day':255.};keys=sys.argv[sys.argv.index('--')+1:]if '--'in sys.argv else list(cases)
s.cycles.samples=12;s.cycles.use_denoising=False;s.cycles.adaptive_threshold=.07
for key in keys:
 st=cases[key];C0=path(st)+[0,1.65,0];fw=path(max(0,st-13))-path(st);fw[1]-=.12;fw/=np.linalg.norm(fw);cam=s.camera;cam.location=world(C0);cam.rotation_euler=world(fw).to_track_quat('-Z','Y').to_euler();cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.lens=24.;cam.data.shift_x=cam.data.shift_y=0.;s.render.filepath=str(O/(key+'.png'));t=time.time();bpy.ops.render.render(write_still=True);rows.append({'case':key,'stationM':st,'actualRender':True,'seconds':time.time()-t});rep['renderRows']=rows;(O/'audit-1616-public.json').write_text(json.dumps(rep,indent=2));print(rows[-1],flush=True)
