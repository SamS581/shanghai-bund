"""Actual retargeted scanned visitor rendered in a clean physical studio.
HSRD-100 by Digital Reality Lab and 100STYLE Dataset – Ian Mason, CC BY 4.0.
No generated replacement appearance, diagnostic not selected scene."""
import bpy,numpy as np,sys,json
from mathutils import Vector
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967/cc0-animated-visitors';D=np.load(R/'scan-leg-mocap-pilot.npz');V=D['vertices'];src=R/'HSR0015-Body-015_LOD2.obj'
vertices=[];uv=[];faces=[];fuv=[]
for row in src.open():
 if row.startswith('v '):vertices.append(list(map(float,row.split()[1:4])))
 elif row.startswith('vt '):uv.append(list(map(float,row.split()[1:3])))
 elif row.startswith('f '):
  f=[v.split('/')for v in row.split()[1:]];assert len(f)==3;faces.append([int(x[0])-1 for x in f]);fuv.append([int(x[1])-1 for x in f])
assert np.allclose(np.array(vertices),D['base']) and np.array_equal(faces,D['faces'])
bpy.ops.object.select_all(action='SELECT');bpy.ops.object.delete(use_global=False)
m=bpy.data.meshes.new('actual scan mesh, retarget trial');m.from_pydata(vertices,[],faces);m.update();o=bpy.data.objects.new('anonymous winter visitor retarget pilot',m);bpy.context.scene.collection.objects.link(o);u=m.uv_layers.new(name='actual scan UV')
for f in m.polygons:
 f.use_smooth=True
 for li,j in zip(f.loop_indices,fuv[f.index]):u.data[li].uv=uv[j]
mat=bpy.data.materials.new('Digital Reality Lab HSRD-100 diffuse');mat.use_nodes=True;nt=mat.node_tree;p=nt.nodes.get('Principled BSDF');im=bpy.data.images.load(str(R/'HSR0015-Body-015_LOD2_u0_v0_diffuse.png'),check_existing=True);im.pack();tex=nt.nodes.new('ShaderNodeTexImage');tex.image=im;nt.links.new(tex.outputs['Color'],p.inputs['Base Color']);p.inputs['Roughness'].default_value=.58;m.materials.append(mat)
s=bpy.context.scene;s.render.engine='CYCLES';s.cycles.samples=64;s.cycles.use_denoising=False;s.render.resolution_x=500;s.render.resolution_y=720;s.render.resolution_percentage=100;s.world.use_nodes=True;s.world.node_tree.nodes.get('Background').inputs['Color'].default_value=(.32,.32,.32,1);s.world.node_tree.nodes.get('Background').inputs['Strength'].default_value=.7
c=np.array([0,1.1,.85]);bpy.ops.mesh.primitive_plane_add(size=200,location=(0,0,-.005));ground=bpy.context.object;g=bpy.data.materials.new('ground matte neutral');g.diffuse_color=(.42,.42,.42,1);ground.data.materials.append(g)
for i,pos in enumerate([(3,-4,4),(-4,-2,3),(1,4,3)]):
 lamp=bpy.data.lights.new(f'key{i}',type='AREA');lamp.energy=350;lamp.shape='DISK';lamp.size=4;ob=bpy.data.objects.new(lamp.name,lamp);s.collection.objects.link(ob);ob.location=Vector(c)+Vector(pos);ob.rotation_euler=(Vector(c)-ob.location).to_track_quat('-Z','Y').to_euler()
cam=bpy.data.cameras.new('scan walk audit');co=bpy.data.objects.new('scan walk audit',cam);s.collection.objects.link(co);s.camera=co;cam.type='ORTHO';cam.ortho_scale=2.05
for frame in (0,12,24,36,47):
 X=V[frame];m.vertices.foreach_set('co',X.astype(np.float32).ravel());m.update();lo,hi=X.min(0),X.max(0);c=(lo+hi)/2
 for tag,di in [('side',(4,0,0))]+([('front',(0,4,0))]if frame in(0,24,47)else[]):
  co.location=Vector(c)+Vector(di);co.rotation_euler=(Vector(c)-co.location).to_track_quat('-Z','Y').to_euler();s.render.filepath=str(R/f'mocap-scan-{tag}-{frame:02}.png');bpy.ops.render.render(write_still=True)
