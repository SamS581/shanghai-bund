"""Actual isolated visual review of original anonymous pose prototypes.
Neutral studio lighting shows geometry, clothing and pose artifacts."""
import bpy,numpy as np,math
from pathlib import Path
from mathutils import Vector
s=bpy.context.scene
obs=sorted([o for o in s.objects if o.type=='MESH' and o.name.startswith('2004 CC0 original anonymous visitor')],key=lambda o:o.name);assert 4<=len(obs)<=6
for i,o in enumerate(obs):
 o.location=(i*1.2-(len(obs)-1)*.6,0,0);o.rotation_euler.z=(0,.13,-.25,.25,-.15,.28)[i];bpy.context.view_layer.update()
 h=o.dimensions.z;o.scale*=([1.68,1.60,1.74,1.57,1.76,1.63][i]/h)
mat=bpy.data.materials.new('studio floor');mat.diffuse_color=(.17,.18,.20,1);bpy.ops.mesh.primitive_plane_add(size=200,location=(0,0,-.015));bpy.context.object.data.materials.append(mat)
def light(name,loc,energy,size):
 d=bpy.data.lights.new(name,'AREA');d.energy=energy;d.shape='DISK';d.size=size;o=bpy.data.objects.new(name,d);s.collection.objects.link(o);o.location=loc;o.rotation_euler=(Vector((0,0,1.1))-o.location).to_track_quat('-Z','Y').to_euler()
light('key',(-3,-4,5),700,4);light('fill',(3,-1,3),450,4)
s.world.use_nodes=True;s.world.node_tree.nodes.get('Background').inputs[0].default_value=(.35,.35,.35,1);s.world.node_tree.nodes.get('Background').inputs[1].default_value=.5
c=bpy.data.cameras.new('prototype review');o=bpy.data.objects.new(c.name,c);s.collection.objects.link(o);s.camera=o;o.location=(0,-6,1.45);o.rotation_euler=(Vector((0,0,.9))-o.location).to_track_quat('-Z','Y').to_euler();c.type='ORTHO';c.ortho_scale=1.2*len(obs)+1.2
s.render.engine='CYCLES';s.cycles.samples=24;s.cycles.use_denoising=False;s.render.resolution_x=1200 if len(obs)>4 else 960;s.render.resolution_y=480;s.render.resolution_percentage=100;s.render.filepath=str(Path.cwd()/'restore/human-assets/anonymous_cc0_visitor_prototypes_review.png');bpy.ops.render.render(write_still=True)
