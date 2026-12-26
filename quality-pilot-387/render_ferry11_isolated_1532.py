"""Actual Cycles physical proof of independent Ferry11 virtual model.
Isolated on approximate river material; not a real berth or completed
route. All geometry authored parametrically, no source photo texture."""
import bpy,bmesh,math,numpy as np,json,time,sys
from pathlib import Path
from mathutils import Vector
P=Path.cwd()/'quality-pilot-387/journey-expansion-1493/ferry11-physical-1528';D=P/'actual-1532';D.mkdir(exist_ok=True);A=np.load(P/'ferry11-1528-mesh.npz')
bpy.ops.wm.read_factory_settings(use_empty=True);s=bpy.context.scene
def mat(name,c,rough=.55,metal=0.,trans=0.):
 m=bpy.data.materials.new(name);m.use_nodes=True;p=m.node_tree.nodes.get('Principled BSDF');p.inputs['Base Color'].default_value=(*c,1);p.inputs['Roughness'].default_value=rough;p.inputs['Metallic'].default_value=metal;p.inputs['Transmission Weight'].default_value=trans;p.inputs['IOR'].default_value=1.45;return m
m=[mat('orange-red steel paint',(.70,.085,.021),.29,.22),mat('off-white aluminum paint',(.82,.83,.79),.34,.14),mat('rubber bumper',(.025,.022,.020),.85),mat('green maritime glazing',(.32,.53,.48),.10,.03,.72),mat('white stainless rail',(.73,.75,.74),.29,.55),mat('gray anti-slip deck',(.28,.29,.27),.80),mat('warm orange upholstery',(.63,.23,.075),.53),mat('lower gray upholstery',(.34,.34,.31),.62),mat('underwater steel coating',(.11,.16,.13),.54),mat('brushed stainless trim',(.50,.55,.54),.26,.72),mat('warm fixtures',(.92,.87,.67),.40),mat('cabin laminate',(.80,.78,.70),.55)]
V=np.stack([A['V'][:,0],A['V'][:,2],A['V'][:,1]],1);F=[tuple(q[q>=0])for q in A['F']];me=bpy.data.meshes.new('1528 vessel');me.from_pydata(V.tolist(),[],F);me.update()
for a in m:me.materials.append(a)
me.polygons.foreach_set('material_index',A['M'].astype('i4'));bm=bmesh.new();bm.from_mesh(me);bmesh.ops.recalc_face_normals(bm,faces=bm.faces);bm.to_mesh(me);bm.free();me.update()
o=bpy.data.objects.new('actual parametric ferry model',me);s.collection.objects.link(o)
# A neutral independent water material with two scales of actual physics
# bumped waves. Not an exact Huangpu photograph or berth geometry.
water=mat('approx Huangpu day water',(.105,.16,.142),.25,.12);n=water.node_tree.nodes;l=water.node_tree.links;b=n.get('Principled BSDF');g=n.new('ShaderNodeTexNoise');g.inputs['Scale'].default_value=4.;g.inputs['Detail'].default_value=4.;bump=n.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.25;bump.inputs['Distance'].default_value=.10;l.new(g.outputs['Fac'],bump.inputs['Height']);l.new(bump.outputs[0],b.inputs['Normal'])
bpy.ops.mesh.primitive_plane_add(size=1800,location=(0,0,0));bpy.context.object.data.materials.append(water)
w=bpy.data.worlds.new('day ambient');w.use_nodes=True;w.node_tree.nodes.get('Background').inputs[0].default_value=(.67,.77,.93,1);w.node_tree.nodes.get('Background').inputs[1].default_value=.8;s.world=w
sun=bpy.data.lights.new('soft sun','SUN');sun.energy=2.0;sun.angle=math.radians(7.);so=bpy.data.objects.new('day sun',sun);s.collection.objects.link(so);so.rotation_euler=(math.radians(26),math.radians(-28),math.radians(-25))
# Soft cabin luminaires physically approximate; no copied museum signage.
for x in [-5,0,5,8]:
 l0=bpy.data.lights.new('upper cabin warm light','AREA');l0.energy=65;l0.color=(1.,.84,.68);l0.shape='DISK';l0.size=1.0;lo=bpy.data.objects.new('cabin light',l0);s.collection.objects.link(lo);lo.location=(x,0,5.62)
c=bpy.data.cameras.new('physical inspection');cam=bpy.data.objects.new('physical inspection',c);s.collection.objects.link(cam);s.camera=cam;s.render.engine='CYCLES';s.cycles.samples=28;s.cycles.use_denoising=False;s.cycles.adaptive_threshold=.055;s.cycles.max_bounces=8;s.cycles.transmission_bounces=5;s.render.resolution_x=900;s.render.resolution_y=600;s.render.resolution_percentage=100;s.render.image_settings.file_format='PNG';s.view_settings.view_transform='AgX'
cases=[('exterior-day',(-12,-31,13),(0,0,3.),48),('upper-saloon-day',(-5,0,4.98),(7.8,2.7,4.65),24)]
rows=[]
for key,C,T,f in cases:
 cam.location=C;cam.rotation_euler=(Vector(T)-Vector(C)).to_track_quat('-Z','Y').to_euler();c.lens=f;c.clip_end=1300;s.render.filepath=str(D/(key+'.png'));t=time.time();bpy.ops.render.render(write_still=True);rows.append({'case':key,'actualRender':True,'seconds':time.time()-t,'cameraXYZ':C,'limits':'Isolated geometry verification, cabin and boarding layout approximate, no exact dock or ferry operation simulated.'});print(rows[-1],flush=True)
(D/'report-1532-public.json').write_text(json.dumps(rows,indent=2))
