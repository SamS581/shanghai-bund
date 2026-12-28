"""Isolated source scan view to fit an original animation rig. Read only the
licensed static scan asset from the selected physical scene; no face identity
or personal metadata. Output orthographic geometry review."""
import bpy,numpy as np,sys,json
from mathutils import Vector
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';P=R/'cc0-animated-visitors';source=sys.argv[-1];name='776 HSRD visitor HSR0015-Body-009'
bpy.ops.object.select_all(action='SELECT');bpy.ops.object.delete(use_global=False)
with bpy.data.libraries.load(source,link=False)as (a,b):
 assert name in a.objects;b.objects=[name]
o=b.objects[0];bpy.context.scene.collection.objects.link(o);o.parent=None;o.matrix_world.identity();o.hide_render=False;o.hide_viewport=False
V=np.array([tuple(v.co)for v in o.data.vertices]);lo,hi=V.min(0),V.max(0);c=(lo+hi)/2
# Set the body upright and centered using its existing local source axes.
print('SOURCE_MESH',name,len(V),lo.tolist(),hi.tolist(),[m.name for m in o.data.materials if m],flush=True)
(P/'rig-scan-local-audit.json').write_text(json.dumps(dict(name=name,vertices=len(V),faces=len(o.data.polygons),bounds=[lo.tolist(),hi.tolist()]),indent=2))
# Use actual scan mesh + packed textures; physical review under diffuse studio light.
s=bpy.context.scene;s.render.engine='CYCLES';s.cycles.samples=64;s.cycles.use_denoising=False;s.render.resolution_x=500;s.render.resolution_y=720;s.render.resolution_percentage=100;s.world.use_nodes=True;s.world.node_tree.nodes.get('Background').inputs['Color'].default_value=(.32,.32,.32,1);s.world.node_tree.nodes.get('Background').inputs['Strength'].default_value=.7
height=hi[2]-lo[2];assert 1.2<height<2.5,height
for i,pos in enumerate([(3,-4,4),(-4,-2,3),(1,4,3)]):
 lamp=bpy.data.lights.new(f'key{i}',type='AREA');lamp.energy=350;lamp.shape='DISK';lamp.size=4;ob=bpy.data.objects.new(lamp.name,lamp);s.collection.objects.link(ob);ob.location=Vector(c)+Vector(pos);ob.rotation_euler=(Vector(c)-ob.location).to_track_quat('-Z','Y').to_euler()
cam=bpy.data.cameras.new('scan audit');co=bpy.data.objects.new('scan audit',cam);s.collection.objects.link(co);s.camera=co;cam.type='ORTHO';cam.ortho_scale=height*1.14
for tag,direction in [('front',(0,-4,0)),('side',(4,0,0)),('back',(0,4,0))]:
 co.location=Vector(c)+Vector(direction);co.rotation_euler=(Vector(c)-co.location).to_track_quat('-Z','Y').to_euler();s.render.filepath=str(P/f'rig-scan-{tag}.png');bpy.ops.render.render(write_still=True)
