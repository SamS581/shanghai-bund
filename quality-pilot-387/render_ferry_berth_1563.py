"""Physical west/east boarding prototypes in the common city scene at
nominal tide. Actual translated views of boarding and vessel saloon;
map anchors preserved, no surveyed new pontoon dimensions. Existing
geometry never overwritten. Coordinate-state tests remain separate."""
import bpy,bmesh,numpy as np,json,math,time,sys
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';src=(p/'render_elevated_city_gallery_1512.py').read_text();exec(compile(src.split('# Reuse exact prior camera')[0],'shared_1512','exec'));J=p/'journey-expansion-1493';D=J/'ferry-boarding-connection-prototype-1555';O=D/'actual-1563';O.mkdir(exist_ok=True);s=bpy.context.scene
bpy.data.objects['1499 gallery'].hide_render=True
R=json.load(open(D/'report.json'));datum=json.load(open(J/'elevated-city-1506/city-mesh-1510-public.json'))['waterDatumY'];A=np.load(J/'ferry11-physical-1528/ferry11-1528-mesh.npz')
def mesh0(name,V,F,M,mats):
 me=bpy.data.meshes.new(name);me.from_pydata(np.stack([V[:,0],-V[:,2],V[:,1]],1).tolist(),[],F);me.update()
 for m in mats:me.materials.append(m)
 me.polygons.foreach_set('material_index',np.asarray(M,'i4'));bm=bmesh.new();bm.from_mesh(me);bmesh.ops.recalc_face_normals(bm,faces=bm.faces);bm.to_mesh(me);bm.free();me.update();ob=bpy.data.objects.new(name,me);s.collection.objects.link(ob);return ob
bp=['pontoon','deck','rail','steel','rubber'];colors=[(.14,.18,.21),(.36,.38,.39),(.53,.57,.6),(.26,.30,.34),(.035,.035,.035)];bmats=[basic('1563 berth '+n,c,.65 if n in ['deck','rubber']else .33,.65 if n in ['rail','steel']else .1)for n,c in zip(bp,colors)]
for m in [bmats[1]]:
 n=m.node_tree.nodes;l=m.node_tree.links;b=n.get('Principled BSDF');g=n.new('ShaderNodeNewGeometry');t=n.new('ShaderNodeTexNoise');t.inputs['Scale'].default_value=35.;t.inputs['Detail'].default_value=2;l.new(g.outputs['Position'],t.inputs['Vector']);bu=n.new('ShaderNodeBump');bu.inputs['Strength'].default_value=.22;bu.inputs['Distance'].default_value=.016;l.new(t.outputs['Fac'],bu.inputs['Height']);l.new(bu.outputs[0],b.inputs['Normal'])
fmats=[]
for i,(name,c) in enumerate([('orange-red steel',(.70,.085,.021)),('off-white aluminum',(.82,.83,.79)),('rubber',(.025,.022,.020)),('green glazing',(.32,.53,.48)),('white rail',(.73,.75,.74)),('grip deck',(.28,.29,.27)),('warm seat',(.63,.23,.075)),('gray seat',(.34,.34,.31)),('underwater steel',(.11,.16,.13)),('steel trim',(.50,.55,.54)),('warm fixture',(.92,.87,.67)),('cabin laminate',(.80,.78,.70))]):
 m=basic('1563 ferry '+name,c,.26 if i in (0,1,3,4,9)else .66,.5 if i in (4,9)else .1);b=m.node_tree.nodes.get('Principled BSDF')
 if i==3:b.inputs['Transmission Weight'].default_value=.72;b.inputs['Roughness'].default_value=.08
 fmats.append(m)
def read_obj(path):
 V=[];F=[];M=[];m=0
 for line in path.read_text().splitlines():
  w=line.split()
  if not w:continue
  if w[0]=='v':V.append([float(q)for q in w[1:4]])
  if w[0]=='usemtl':m=bp.index(w[1])
  if w[0]=='f':F.append(tuple(int(q.split('/')[0])-1 for q in w[1:]));M.append(m)
 return np.asarray(V),F,np.asarray(M)
berths={};vessels={};coords={}
for side in ['jinling','dongchang']:
 q=R['berths'][side]['examplePoses']['0'];V,F,M=read_obj(D/q['obj']);V[:,1]+=datum;berths[side]=mesh0('1563 physical '+side+' berth',V,F,M,bmats)
 x=np.array(q['vesselXDirectionXZ']);z=np.array(q['vesselZDirectionXZ']);origin=np.array(q['vesselOriginXYZ']);origin[1]+=datum;local=A['V'];XZ=origin[[0,2]]+local[:,0,None]*x+local[:,2,None]*z;VV=np.stack([XZ[:,0],local[:,1]+origin[1],XZ[:,1]],1);FF=[tuple(q[q>=0])for q in A['F']];vessels[side]=mesh0('1563 moored Ferry11 '+side,VV,FF,A['M'],fmats);P0=np.array(q['points']);P0[:,1]+=datum;coords[side]={'points':P0,'origin':origin,'vesselX':x,'vesselZ':z}
# Actual shared-scene clearance ray test at each route segment, both
# sides. Only expected supporting vessel/pontoon first hit qualifies.
bpy.context.view_layer.update();dg=bpy.context.evaluated_depsgraph_get();rows=[]
for side,q in coords.items():
 pts=q['points'];total=0;counts={};err=[]
 for a,b in zip(pts[:-1],pts[1:]):
  for t in np.linspace(.025,.975,30):
   P0=a+t*(b-a);C0=world(P0+[0,1.65,0]);d0=Vector((0,0,-1));total+=1
   for k in range(20):
    hit,pt,nn,idx,obj,_=s.ray_cast(dg,C0,d0,distance=3.0)
    if not hit:break
    if obj.hide_render:C0=pt+d0*.015;continue
    break
   label=obj.name if hit else 'no_hit';counts[label]=counts.get(label,0)+1
   if hit:err.append(float(abs(pt.z-P0[1])))
 rows.append({'side':side,'samples':total,'firstHitCounts':counts,'medianAbsoluteSupportHeightErrorM':float(np.median(err))if err else None})
(O/'shared-berth-rays-1563-public.json').write_text(json.dumps({'waterDatumY':datum,'normalEyeHeightM':1.65,'tests':rows,'limits':'Actual candidate mesh ray support, not a collision/rigging certification. Mapped shore may be approximate.'},indent=2));print('1563 berth rays',rows,flush=True)
sun=bpy.data.lights.new('1563 day sun','SUN');sun.energy=1.15;sun.angle=math.radians(9);so=bpy.data.objects.new(sun.name,sun);s.collection.objects.link(so);so.rotation_euler=(.6,-.5,.1);w=s.world.node_tree.nodes.get('Background');w.inputs[0].default_value=(.64,.74,.88,1);w.inputs[1].default_value=.85;s.cycles.samples=8;s.cycles.use_denoising=False;s.cycles.adaptive_threshold=.065;s.render.resolution_x=768;s.render.resolution_y=512;s.render.resolution_percentage=100;s.render.use_persistent_data=False
cases=['jinling-gangway-day','jinling-board-day','dongchang-gangway-day'];keys=sys.argv[sys.argv.index('--')+1:]if '--'in sys.argv else cases
results=[]
for key in keys:
 side=key.split('-')[0];q=coords[side];P0=q['points']
 if '-board-'in key:C0=P0[3]+[0,1.65,0];target=P0[6]+[0,1.45,0]
 else:C0=(P0[0]+P0[1])*.5+[0,1.65,0];target=P0[3]+[0,1.45,0]
 d0=target-C0;d0/=np.linalg.norm(d0);cam=s.camera;cam.location=world(C0);cam.rotation_euler=world(d0).to_track_quat('-Z','Y').to_euler();cam.data.lens=25;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.shift_x=cam.data.shift_y=0.;cam.data.clip_end=20000;s.render.filepath=str(O/(key+'.png'));bpy.context.view_layer.update();t=time.time();bpy.ops.render.render(write_still=True);row={'case':key,'actualRender':True,'cameraWorldM':C0.tolist(),'seconds':time.time()-t,'nominalTideRelativeM':0.,'waterDatumY':datum,'limits':'Candidate physical model based on archival mapped footprint and current verified component descriptions; exact 2026 berth geometry/operational configuration not confirmed. No complete route or final realism claim.'};results.append(row);(O/'report-1563-public.json').write_text(json.dumps(results,indent=2));print(row,flush=True)
