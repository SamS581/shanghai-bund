"""Actual offline render of four generic seated avatar templates on a
generic stone bench. Diagnostic only: geometry/contact/textures before
using them in the physical Bund experience."""
import bpy,json,math
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387/assets/rocketbox-769';D=json.load(open(p/'templates-771-public.json'));s=bpy.context.scene
def cube(name,c,scale,color):
 m=bpy.data.materials.new(name);m.diffuse_color=(*color,1);bpy.ops.mesh.primitive_cube_add(size=1,location=c);o=bpy.context.object;o.name=name;o.scale=scale;o.data.materials.append(m);return o
cube('diagnostic stone bench',(0,.17,.22),(4.0,.58,.44),(.27,.25,.24));cube('ground plane',(0,0,-.035),(200,200,.07),(.25,.24,.22))
for i,name in enumerate(['Female_Adult_04','Female_Adult_09','Male_Adult_04','Male_Adult_07']):
 q=next(q for q in D['templates'] if q['avatar']==name and q['pose']==('neutral_01' if i%2==0 else 'relaxed_01'));c=bpy.data.collections[q['collection']];o=bpy.data.objects.new('preview seat '+name,None);o.instance_type='COLLECTION';o.instance_collection=c;bpy.context.collection.objects.link(o);scale=.44/q['seatContactAboveFeetM'];o.scale=(scale,scale,scale);o.location=((i-1.5)*.84,.12,0);o.rotation_euler.z=(i-1.5)*.13
bpy.ops.object.camera_add(location=(.3,-5.6,2.05));cam=bpy.context.object;cam.rotation_euler=(Vector((0,0,.85))-cam.location).to_track_quat('-Z','Y').to_euler();cam.data.lens=51;s.camera=cam
w=bpy.data.worlds.new('preview world');w.use_nodes=True;w.node_tree.nodes.get('Background').inputs['Color'].default_value=(.7,.77,.85,1);w.node_tree.nodes.get('Background').inputs['Strength'].default_value=.7;s.world=w
bpy.ops.object.light_add(type='AREA',location=(1,-3,5));bpy.context.object.data.energy=500;bpy.context.object.data.shape='DISK';bpy.context.object.data.size=5
s.render.engine='CYCLES';s.cycles.samples=24;s.cycles.use_denoising=False;s.render.resolution_x=900;s.render.resolution_y=550;s.render.resolution_percentage=100;s.render.filepath=str(p/'seated-771-preview-actual.png');bpy.ops.render.render(write_still=True)
