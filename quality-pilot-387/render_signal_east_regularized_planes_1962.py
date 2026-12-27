"""Actual offline Cycles test of a static native-textured long-baseline skyline.
The prior projected city and the trial use identical reserved cameras. Overlay
and isolated variants are diagnostic; no production scene is changed or saved.
"""
import bpy,json,time,numpy as np,sys
from pathlib import Path
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-east-multiview-1958'
Q=next(q for q in json.load(open(J/'signal-north-water-1951/water-extra-cameras-public.json')) if q['row']==45)
CAM=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C']
A=np.load(O/'east-training-triangulation-private.npz')['A'];f=A[2];r=A[0];u=-A[1]
ref=int(sys.argv[-1]);D=np.load(O/f'east-native-regularized-cells{ref}-private.npz');s=bpy.context.scene;cam=s.camera
def w(p):return Vector((p[0],-p[2],p[1]))
verts=D['position'][:,[0,2,1]].copy();verts[:,1]*=-1
mesh=bpy.data.meshes.new('1962 joint vertical facade planes triangulated east skyline');mesh.from_pydata(verts.tolist(),[],D['quads'].tolist());mesh.update()
uv=mesh.uv_layers.new(name='Native fixed panorama projection')
vi=np.empty(len(mesh.loops),np.int32);mesh.loops.foreach_get('vertex_index',vi);uv.data.foreach_set('uv',D['uv'][vi].ravel())
o=bpy.data.objects.new('1962 joint vertical facade planes native-textured long-baseline skyline trial',mesh);s.collection.objects.link(o)
mat=bpy.data.materials.new('1962 joint vertical facade planes observed dusk radiance');mat.use_nodes=True;n=mat.node_tree.nodes;n.clear();L=mat.node_tree.links
tex=n.new('ShaderNodeTexImage');tex.image=bpy.data.images.load(str(O/f'view{ref:02d}-private.jpg'),check_existing=True);tex.interpolation='Linear'
em=n.new('ShaderNodeEmission');L.new(tex.outputs['Color'],em.inputs['Color']);em.inputs['Strength'].default_value=1
out=n.new('ShaderNodeOutputMaterial');L.new(em.outputs[0],out.inputs['Surface']);mesh.materials.append(mat)
old=[a for a in s.objects if a.type=='MESH' and any(m and m.name.startswith('1672 projected 407 east dusk') for m in a.data.materials)];orig={a.name:a.hide_render for a in old}
s.render.resolution_x=1200;s.render.resolution_y=700;s.render.resolution_percentage=75;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.shift_x=0;cam.data.shift_y=(700*.78-350)/1200;cam.data.lens=36*675/1200
s.render.use_border=True;s.render.use_crop_to_border=True;s.render.border_min_x=0;s.render.border_max_x=1;s.render.border_min_y=1-564/700;s.render.border_max_y=1
s.cycles.samples=24;s.cycles.adaptive_threshold=.12;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='2048'
s.render.use_persistent_data=False
rep={'limits':'Offline same-camera physical mesh comparison; candidate is training-only fixed geometry and fixed texture, not a billboard or screen overlay. Isolated variant hides six prior east projection material groups to show missing geometry. All selected assets untouched.','oldMeshUsers':len(old),'vertices':len(mesh.vertices),'triangles':len(mesh.polygons),'viewTransform':s.view_settings.view_transform,'views':[]}
for row in ([45,60] if ref==53 else [73,85]):
 cam.location=w(CAM[row]);cam.rotation_euler=w(f).to_track_quat('-Z','Y').to_euler();bpy.context.view_layer.update()
 p=world_to_camera_view(s,cam,w(CAM[row]+f*1000));print('principal',row,p[:],flush=True);assert abs(p.x-.5)<1e-4 and abs(p.y-.22)<1e-4,(p[:],cam.data.shift_y)
 for label in ['isolated','overlay']:
  o.hide_render=label=='current'
  for a in old:a.hide_render=True if label=='isolated' else orig[a.name]
  bpy.context.view_layer.update();s.render.filepath=str(O/f'east{row}-regularized-{ref}-{label}-private.png');now=time.time();bpy.ops.render.render(write_still=True)
  rep['views'].append({'row':row,'variant':label,'seconds':time.time()-now})
  (O/f'east-native-regularized-render{ref}-public.json').write_text(json.dumps(rep,indent=2))
