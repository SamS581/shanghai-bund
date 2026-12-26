"""Actual petal-shaped Pearl 259m gallery test. Preserve prior 1546
tower structure; replace candidate gallery and its duplicate clamps only.
No real-world structural or access certification."""
import bpy,bmesh,json,math,numpy as np,time,sys
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';src=(p/'render_pearl_ring_refined_1551.py').read_text();exec(compile(src.split('# Candidate gallery optical aperture')[0],'refined_ring_1551','exec'));D=p/'journey-expansion-1493'/'pearl-gallery-petal-physical-candidate';O=D/'actual-1595';O.mkdir(exist_ok=True);a=json.load(open(D/'pearl-gallery-petal-public.json'));C0=json.load(open(D/'petal-integration-public.json'));A=np.load(D/'pearl-gallery-petal-mesh.npz')
hidden=[]
for name in C0['hideOnlyInNewCandidate']:
 ob0=bpy.data.objects.get(name)
 if ob0:ob0.hide_render=True;hidden.append(name)
mats=[]
for i,q in enumerate(a['materials']):
 m=basic('1595 petal '+q['name'],tuple(q['rgb']),q['roughness'],q.get('metallic',0));b=m.node_tree.nodes.get('Principled BSDF');b.inputs['Transmission Weight'].default_value=q.get('transmission',0.);b.inputs['IOR'].default_value=q.get('ior',1.48)
 if 'emission'in q:b.inputs['Emission Color'].default_value=(.94,.95,.87,1);b.inputs['Emission Strength'].default_value=1.8
 if i==2:
  N=m.node_tree.nodes;L=m.node_tree.links;geo=N.new('ShaderNodeNewGeometry');noise=N.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=55;noise.inputs['Detail'].default_value=4;L.new(geo.outputs['Position'],noise.inputs['Vector']);mx=N.new('ShaderNodeMixRGB');L.new(noise.outputs['Fac'],mx.inputs[0]);c=np.array(q['rgb']);mx.inputs[1].default_value=(*(c*.74),1);mx.inputs[2].default_value=(*(np.minimum(c*1.12,1)),1);L.new(mx.outputs[0],b.inputs['Base Color']);bu=N.new('ShaderNodeBump');bu.inputs['Strength'].default_value=.23;bu.inputs['Distance'].default_value=.004;L.new(noise.outputs['Fac'],bu.inputs['Height']);L.new(bu.outputs[0],b.inputs['Normal'])
 mats.append(m)
V=A['vertices'];F=A['triangles'];M=A['material_ids'];G=A['group_ids'];objects=[]
for gid in range(7):
 sel=G==gid;v=np.unique(F[sel]);j=np.full(len(V),-1,'i4');j[v]=np.arange(len(v));me=bpy.data.meshes.new('1595 petal group %d'%gid);me.from_pydata(np.stack([V[v,0],-V[v,2],V[v,1]],1).tolist(),[],j[F[sel]].tolist());me.update()
 for m in mats:me.materials.append(m)
 me.polygons.foreach_set('material_index',M[sel].astype('i4'));ob0=bpy.data.objects.new(me.name,me);s.collection.objects.link(ob0);objects.append(ob0)
w=s.world.node_tree.nodes.get('Background');w.inputs[0].default_value=(.66,.77,.92,1);w.inputs[1].default_value=.8;sunobj.hide_render=False
s.cycles.samples=16;s.cycles.use_denoising=False;s.cycles.adaptive_threshold=.06;s.render.resolution_x=768;s.render.resolution_y=576;s.render.resolution_percentage=100;s.render.use_persistent_data=False
keys=sys.argv[sys.argv.index('--')+1:]if '--'in sys.argv else ['old-1551-camera-matched','glass-eye-west-outward','opaque-inner-tangent','glass-neighbor-petal'];rows=[]
for case in C0['renderCases']:
 key=case['case']
 if key not in keys:continue
 for i,ob0 in enumerate(objects):ob0.hide_render=i not in case['groups']
 c=np.array(case['worldCameraXYZ']);fw=np.array(case['worldForward']);cam=s.camera;cam.location=world(c);cam.rotation_euler=world(fw).to_track_quat('-Z','Y').to_euler();cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.lens=36/(2*math.tan(math.radians(case['horizontalFovDeg'])/2));cam.data.shift_x=cam.data.shift_y=0.;cam.data.clip_end=20000
 # Actual scene ray from the eye downward, ignore only explicitly hidden objects.
 bpy.context.view_layer.update();dg=bpy.context.evaluated_depsgraph_get();pos=world(c);u=Vector((0,0,-1));first='no-hit'
 for _ in range(20):
  hit,pt,nn,idx,obj,_=s.ray_cast(dg,pos,u,distance=2.0)
  if not hit:break
  if obj.hide_render:pos=pt+u*.01;continue
  first=obj.name;break
 s.render.filepath=str(O/(key+'.png'));t=time.time();bpy.ops.render.render(write_still=True);rows.append({'case':key,'cameraWorldM':c.tolist(),'actualRender':True,'floorFirstVisibleObject':first,'hiddenPriorObjects':hidden,'seconds':time.time()-t,'limits':'Source-informed petal shape and materials; unsupported corridor dimensions, exterior appearance, structural and access details remain approximate.'});(O/'report-1595-public.json').write_text(json.dumps(rows,indent=2));print(rows[-1],flush=True)
