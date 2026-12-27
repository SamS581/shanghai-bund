"""Fast isolated Cycles alpha coverage audit: fixed 3D mesh vs local planar cells.
No existing scene loaded or changed; output RGBA projection from independent cameras.
"""
import bpy,numpy as np,json,time
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-east-multiview-1958'
CAM=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];A=np.load(O/'east-training-triangulation-private.npz')['A'];f=A[2]
bpy.ops.object.select_all(action='SELECT');bpy.ops.object.delete(use_global=False)
s=bpy.context.scene;s.render.engine='CYCLES';s.cycles.samples=4;s.cycles.use_denoising=False;s.render.film_transparent=True
s.view_settings.view_transform='Standard';s.render.image_settings.file_format='PNG';s.render.image_settings.color_mode='RGBA'
s.render.resolution_x=1200;s.render.resolution_y=700;s.render.resolution_percentage=50;s.render.use_border=True;s.render.use_crop_to_border=True;s.render.border_min_x=0;s.render.border_max_x=1;s.render.border_min_y=1-564/700;s.render.border_max_y=1
cam=bpy.data.objects.new('camera',bpy.data.cameras.new('camera'));s.collection.objects.link(cam);s.camera=cam;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.shift_y=(700*.78-350)/1200;cam.data.lens=36*675/1200;cam.data.clip_end=4500
def w(p):return Vector((p[0],-p[2],p[1]))
mat=bpy.data.materials.new('native observed radiance');mat.use_nodes=True;n=mat.node_tree.nodes;n.clear();L=mat.node_tree.links
tex=n.new('ShaderNodeTexImage');tex.image=bpy.data.images.load(str(O/'view59-private.jpg'));em=n.new('ShaderNodeEmission');L.new(tex.outputs['Color'],em.inputs['Color']);out=n.new('ShaderNodeOutputMaterial');L.new(em.outputs[0],out.inputs['Surface'])
rep=[]
for label,file,faces in [('tri','east-native-piecewise59-private.npz','triangles'),('cells','east-native-fixed-cells59-private.npz','quads')]:
 D=np.load(O/file);mesh=bpy.data.meshes.new(label);verts=D['position'][:,[0,2,1]].copy();verts[:,1]*=-1;mesh.from_pydata(verts.tolist(),[],D[faces].tolist());mesh.update()
 uv=mesh.uv_layers.new();vi=np.zeros(len(mesh.loops),np.int32);mesh.loops.foreach_get('vertex_index',vi);uv.data.foreach_set('uv',D['uv'][vi].ravel())
 obj=bpy.data.objects.new(label,mesh);s.collection.objects.link(obj);mesh.materials.append(mat)
 for row in [45,60,73,85]:
  cam.location=w(CAM[row]);cam.rotation_euler=w(f).to_track_quat('-Z','Y').to_euler();s.render.filepath=str(O/f'coverage-{row}-{label}-private.png');start=time.time();bpy.ops.render.render(write_still=True);rep.append({'row':row,'variant':label,'seconds':time.time()-start})
 bpy.data.objects.remove(obj,do_unlink=True);bpy.data.meshes.remove(mesh)
(O/'east-fixed-coverage-render-public.json').write_text(json.dumps(rep,indent=2))
