"""Actual candidate panoramic elevator interior at 30/60/80m.
Source-confirmed round 90m lift, inferred compact radius and cabin detail.
No ride through last blocked landing and no real-world clearance claim."""
import bpy,bmesh,json,numpy as np,time,sys,math
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';src=(p/'render_pearl_physical_shared_1537.py').read_text();exec(compile(src.split('# Same approximate source aerial camera')[0],'tower1537','exec'));D=p/'journey-expansion-1493'/'visitor-transfer-physical-candidate';O=D/'actual-1592';O.mkdir(exist_ok=True);a=json.load(open(D/'pearl-transfer-compact-public.json'));A=np.load(D/'pearl-transfer-compact-mesh.npz');mats=[]
for i,q in enumerate(a['materials']):
 m=basic('1592 transfer '+q['name'],tuple(q['rgb']),q['roughness'],q.get('metallic',0));b=m.node_tree.nodes.get('Principled BSDF');b.inputs['Transmission Weight'].default_value=q.get('transmission',0);b.inputs['IOR'].default_value=q.get('ior',1.48)
 if 'emission'in q:b.inputs['Emission Color'].default_value=(.92,.94,.89,1);b.inputs['Emission Strength'].default_value=2.4
 if i in (2,3):
  N=m.node_tree.nodes;L=m.node_tree.links;geo=N.new('ShaderNodeNewGeometry');noise=N.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=45;noise.inputs['Detail'].default_value=4;L.new(geo.outputs['Position'],noise.inputs['Vector']);mx=N.new('ShaderNodeMixRGB');L.new(noise.outputs['Fac'],mx.inputs[0]);c=np.array(q['rgb']);mx.inputs[1].default_value=(*(c*.68),1);mx.inputs[2].default_value=(*(np.minimum(c*1.15,1)),1);L.new(mx.outputs[0],b.inputs['Base Color']);bu=N.new('ShaderNodeBump');bu.inputs['Strength'].default_value=.2;bu.inputs['Distance'].default_value=.005;L.new(noise.outputs['Fac'],bu.inputs['Height']);L.new(bu.outputs[0],b.inputs['Normal'])
 mats.append(m)
V=A['vertices'];F=A['triangles'];M=A['material_ids'];G=A['group_ids']
def imp(sel,name):
 v=np.unique(F[sel]);j=np.full(len(V),-1,'i4');j[v]=np.arange(len(v));me=bpy.data.meshes.new(name);me.from_pydata(np.stack([V[v,0],-V[v,2],V[v,1]],1).tolist(),[],j[F[sel]].tolist());me.update()
 for m in mats:me.materials.append(m)
 me.polygons.foreach_set('material_index',M[sel].astype('i4'));bm=bmesh.new();bm.from_mesh(me);bmesh.ops.recalc_face_normals(bm,faces=bm.faces);bm.to_mesh(me);bm.free();me.update();ob0=bpy.data.objects.new(name,me);s.collection.objects.link(ob0);return ob0
cab=imp(G<3,'1592 moving panoramic cabin and closed curved doors');fixed=imp(G>=3,'1592 estimated fixed guide rails and landing')
axis=np.array(a['axisXZ']);grade=float(a['baseGradeY']);w=s.world.node_tree.nodes.get('Background');w.inputs[0].default_value=(.70,.79,.91,1);w.inputs[1].default_value=.95;sunobj.hide_render=False
light=bpy.data.lights.new('1592 neutral cabin light','AREA');light.energy=50;light.color=(.96,.98,1);light.shape='DISK';light.size=1.6;lo=bpy.data.objects.new(light.name,light);s.collection.objects.link(lo)
s.cycles.samples=12;s.cycles.use_denoising=False;s.cycles.adaptive_threshold=.06;s.render.resolution_x=768;s.render.resolution_y=512;s.render.resolution_percentage=100;s.render.use_persistent_data=False
cases={'ride-30m-west-day':30.,'ride-60m-west-day':60.,'ride-80m-west-day':80.};keys=sys.argv[sys.argv.index('--')+1:]if '--'in sys.argv else list(cases);rows=[]
for key in keys:
 height=cases[key];cab.location=world([0,height,0]);lo.location=world([axis[0],grade+height+2.45,axis[1]]);C0=np.array([axis[0]+.44,grade+height+1.65,axis[1]]);fw=np.array([-1.,-.15,.03]);fw/=np.linalg.norm(fw);cam=s.camera;cam.location=world(C0);cam.rotation_euler=world(fw).to_track_quat('-Z','Y').to_euler();cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.lens=19.;cam.data.shift_x=cam.data.shift_y=0.;cam.data.clip_end=20000;bpy.context.view_layer.update();dg=bpy.context.evaluated_depsgraph_get();counts={}
 for y in [-.25,0.,.25]:
  for z in [-.45,0.,.45]:
   u=world(np.array([-1.,y,z]));u.normalize();hit,pt,nn,i,obj,_=s.ray_cast(dg,world(C0),u,distance=5.9);n=obj.name if hit else 'no hit';counts[n]=counts.get(n,0)+1
 s.render.filepath=str(O/(key+'.png'));t=time.time();bpy.ops.render.render(write_still=True);rows.append({'case':key,'heightRelativeToGradeM':height,'actualRender':True,'cameraWorldM':C0.tolist(),'firstLocalRayHits':counts,'seconds':time.time()-t,'limits':'Compact inferred cabin, actual simulated ride position, historical exterior with source informed geometry. No 90m docking or clearance certification.'});(O/'report-1592-public.json').write_text(json.dumps(rows,indent=2));print(rows[-1],flush=True)
