"""Actual isolated physical preview and reusable looping in-place gait morph animation
of the one numerically qualified licensed scan primitive inferred gait deformation. Real
source texture, high detail original scan mesh, exact matched phases,
same physical lighting and walking-eye view. Synthetic rigged movement,
no actual captured person motion or Bund visitor identity.
"""
import bpy,json,numpy as np,math,os
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387/assets/hsrd-1438';r=p/'rig-pilot-1472/idle-skin-1474';D=json.load(open(r/'idle-skin-1474-public.json'));assert D['qualifiedPrimitiveDeformation'];A=np.load(r/'idle-clothed-scan-1474-private.npz');V=A['sourcePositionsLOD1'];F=A['F'];UV=A['UV'];L=A['UVIndices'];variant=int(os.environ.get('BUND_GAIT_VARIANT','1480'));g=r/f'walk-ik-{variant}';G=json.load(open(g/f'walk-ik-{variant}-public.json'));assert G['qualifiedPrimitiveGaitGeometry'];frames=np.load(g/f'walk-ik-{variant}-private.npz')['phasePositions'];o=g/f'actual-walk-{variant}';fps=120;step=round(G['cycleSeconds']*fps/12);assert abs(step*12/fps-G['cycleSeconds'])<1e-6;keyFrames=[1+step*i for i in range(13)];sampleFrames=keyFrames[:12:3];o.mkdir(exist_ok=True);bpy.ops.wm.read_factory_settings(use_empty=True);s=bpy.context.scene;bpy.context.preferences.filepaths.save_version=0
mesh=bpy.data.meshes.new('1478 licensed original scan rig mesh');mesh.vertices.add(len(V));mesh.vertices.foreach_set('co',V.ravel());mesh.loops.add(F.size);mesh.loops.foreach_set('vertex_index',F.ravel());mesh.polygons.add(len(F));mesh.polygons.foreach_set('loop_start',np.arange(len(F),dtype='i4')*3);mesh.polygons.foreach_set('loop_total',np.full(len(F),3,'i4'));mesh.update(calc_edges=True);uv=mesh.uv_layers.new(name='UVMap');uv.data.foreach_set('uv',UV[L].ravel());mesh.polygons.foreach_set('use_smooth',np.ones(len(F),'?'))
ma=bpy.data.materials.new('1478 actual licensed source clothing texture');ma.use_nodes=True;n=ma.node_tree.nodes;l=ma.node_tree.links;b=n.get('Principled BSDF');b.inputs['Roughness'].default_value=.65;b.inputs['Specular IOR Level'].default_value=.32;t=n.new('ShaderNodeTexImage');t.image=bpy.data.images.load(str(p/'mesh-1441'/D['sourceTexturePath']),check_existing=True);t.image.pack();l.new(t.outputs['Color'],b.inputs['Base Color']);mesh.materials.append(ma)
ob=bpy.data.objects.new('1478 anonymous licensed scanned walk pilot',mesh);s.collection.objects.link(ob);basis=ob.shape_key_add(name='Basis');keys=[]
for i in range(12):
 k=ob.shape_key_add(name='1478 walk phase '+str(i));k.data.foreach_set('co',frames[i].ravel());keys.append(k)
for i,k in enumerate(keys):
 for j,t0 in enumerate(keyFrames):
  k.value=float(i==j%12);k.keyframe_insert(data_path='value',frame=t0)
# Piecewise linear interpolation avoids overshoot; exact source loop.
a=ob.data.shape_keys.animation_data.action
try:
 for fc in a.fcurves:
  for k in fc.keyframe_points:k.interpolation='LINEAR'
except AttributeError:pass
s.frame_start=1;s.frame_end=step*12;s.render.fps=fps
# Actual matched animated vertex data check at four key phases and
# loop endpoint, not just numerical standalone array.
checks=[]
for i,f in enumerate(keyFrames):
 s.frame_set(f);bpy.context.view_layer.update();dg=bpy.context.evaluated_depsgraph_get();ev=ob.evaluated_get(dg);m=ev.to_mesh();vv=np.empty(len(m.vertices)*3,'f4');m.vertices.foreach_get('co',vv);ev.to_mesh_clear();vv=vv.reshape(-1,3);err=float(np.max(abs(vv-frames[i%12])));assert err<1e-5,(f,err);checks.append({'frame':f,'actualEvaluatedMeshMaxErrorM':err})
s.frame_set(1);s.render.engine='CYCLES';s.cycles.samples=48;s.cycles.use_denoising=False;s.render.resolution_x=640;s.render.resolution_y=768;s.render.resolution_percentage=100;s.view_settings.view_transform='Standard';s.view_settings.look='None';s.render.image_settings.file_format='PNG'
world=bpy.data.worlds.new('1474 physical studio overcast');world.use_nodes=True;world.node_tree.nodes.get('Background').inputs[0].default_value=(.62,.72,.82,1);world.node_tree.nodes.get('Background').inputs[1].default_value=.7;s.world=world
def area(name,pos,color,power,size):
 l=bpy.data.lights.new(name,'AREA');l.color=color;l.energy=power;l.shape='DISK';l.size=size;ob0=bpy.data.objects.new(name,l);s.collection.objects.link(ob0);ob0.location=pos;ob0.rotation_euler=(Vector((0,0,1.05))-ob0.location).to_track_quat('-Z','Y').to_euler()
area('1474 physical key',(-3,4,5),(1,.93,.83),450,4);area('1474 physical fill',(3,-1,3),(.76,.85,1),200,4)
m0=bpy.data.meshes.new('1474 neutral floor');m0.from_pydata([(-10,-10,-.001),(10,-10,-.001),(10,10,-.001),(-10,10,-.001)],[],[(0,1,2,3)]);m0.update();floor=bpy.data.objects.new('1474 physical studio floor',m0);s.collection.objects.link(floor);mf=bpy.data.materials.new('1474 neutral floor material');mf.diffuse_color=(.20,.20,.20,1);m0.materials.append(mf)
ca=bpy.data.cameras.new('1474 walking-eye camera');cam=bpy.data.objects.new('1474 walking-eye camera',ca);s.collection.objects.link(cam);s.camera=cam;cam.data.sensor_fit='VERTICAL';cam.data.sensor_height=24;cam.data.lens=25
rows=[]
for j,th in enumerate((math.radians(135),math.radians(85))):
 cam.location=(2.95*math.cos(th),2.95*math.sin(th),1.65);cam.rotation_euler=(Vector((0,0,.9))-cam.location).to_track_quat('-Z','Y').to_euler()
 for i,f in enumerate(sampleFrames):
  s.frame_set(f);fn=o/(f'heading-{j}-phase-{i}.png');s.render.filepath=str(fn)
  if not fn.exists():bpy.ops.render.render(write_still=True)
  assert fn.stat().st_size>10000;rows.append({'actual':True,'heading':j,'phaseIndex':i,'frame':f,'timeS':(f-1)/fps,'cameraHeightM':1.65,'meshVertices':len(V),'meshFaces':len(F)});print('1478 actual walk',j,i,flush=True)
s.frame_set(1);bpy.ops.wm.save_as_mainfile(filepath=str(g/f'licensed-scan-walk-preview-{variant}-private.blend'),compress=True)
rep={'actualFrames':rows,'evaluatedMeshChecks':checks,'loopFPS':fps,'loopFrames':step*12,'variant':variant,'inferredRootVelocityMPerS':G['inferredRootVelocityMPerS'],'source':'HSRD-100, Digital Reality Lab, CC BY 4.0','limits':'Actual isolated studio physical preview of synthetic subtle primitive inferred gait deformation, original licensed scan texture and mesh. Looping morph animation available; not natural gait validation, no exact source subject movement or integrated Bund result.'};(o/f'actual-walk-{variant}-public.json').write_text(json.dumps(rep,indent=2))
