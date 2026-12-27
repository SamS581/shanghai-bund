"""Audit source geometry/materials without loading the city scene."""
import bpy,sys,json,numpy as np
from pathlib import Path
from mathutils import Vector
assets=Path.cwd()/'quality-pilot-387/cc0-tree-assets-1988'
name=sys.argv[-1];path=assets/name
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=str(path))
meshes=[];bounds=[]
for o in bpy.context.scene.objects:
 if o.type!='MESH':continue
 p=np.array([o.matrix_world@Vector(v)for v in o.bound_box]);bounds.extend(p)
 o.data.calc_loop_triangles()
 meshes.append({'name':o.name,'vertices':len(o.data.vertices),'triangles':len(o.data.loop_triangles),'materials':[m.name for m in o.data.materials]})
bounds=np.array(bounds)
print('ASSET AUDIT',json.dumps({'asset':name,'boundsMin':bounds.min(axis=0).tolist(),'boundsMax':bounds.max(axis=0).tolist(),'objects':meshes,'images':[{'name':i.name,'size':list(i.size)} for i in bpy.data.images]}),flush=True)
# Render small geometry/material sample, no site photography; use neutral scene.
s=bpy.context.scene;s.render.engine='CYCLES';s.cycles.samples=24;s.cycles.use_denoising=False;s.render.resolution_x=500;s.render.resolution_y=340;s.render.resolution_percentage=100
world=bpy.data.worlds.new('Neutral');world.use_nodes=True;s.world=world;world.node_tree.nodes['Background'].inputs[0].default_value=(.62,.68,.77,1);world.node_tree.nodes['Background'].inputs[1].default_value=.9
center=Vector((bounds.min(0)+bounds.max(0))/2);diam=max(bounds.max(0)-bounds.min(0))
bpy.ops.object.camera_add(location=center+Vector((1.5,-1.5,.75))*diam);cam=bpy.context.object;cam.rotation_euler=(center-cam.location).to_track_quat('-Z','Y').to_euler();cam.data.type='ORTHO';cam.data.ortho_scale=diam*1.45;s.camera=cam
bpy.ops.object.light_add(type='AREA',location=center+Vector((-.8,-1.1,2))*diam);light=bpy.context.object;light.data.energy=500*diam*diam;light.data.shape='DISK';light.data.size=diam;light.rotation_euler=(center-light.location).to_track_quat('-Z','Y').to_euler()
s.render.filepath=str(assets/(path.stem+'-audit.png'));bpy.ops.render.render(write_still=True)
print('RENDERED',s.render.filepath,flush=True)
