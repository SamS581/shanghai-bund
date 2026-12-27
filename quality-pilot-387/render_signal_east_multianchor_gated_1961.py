"""Actual Cycles trial of fixed multi-anchor skyline with static fallback gating.
Fallback uses world position in training-anchor coordinates, not user camera;
no screen-space or moving billboard. Candidate output is diagnostic only.
"""
import bpy,numpy as np,json,time
from pathlib import Path
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-east-multiview-1958'
C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C']
A=np.load(O/'east-training-triangulation-private.npz')['A'];f=A[2]
s=bpy.context.scene;cam=s.camera;anchors=[53,59,77]
def w(p):return Vector((p[0],-p[2],p[1]))
new=[]
for i in anchors:
 D=np.load(O/f'east-native-merged-cells{i}-private.npz');verts=D['position'][:,[0,2,1]].copy();verts[:,1]*=-1
 mesh=bpy.data.meshes.new(f'1961 merged fixed skyline {i}');mesh.from_pydata(verts.tolist(),[],D['quads'].tolist());mesh.update()
 uv=mesh.uv_layers.new(name='Native fixed photographic cell');vi=np.empty(len(mesh.loops),np.int32);mesh.loops.foreach_get('vertex_index',vi);uv.data.foreach_set('uv',D['uv'][vi].ravel())
 o=bpy.data.objects.new(f'1961 merged fixed skyline {i}',mesh);s.collection.objects.link(o);new.append(o)
 m=bpy.data.materials.new(f'1961 fixed radiance row {i}');m.use_nodes=True;n=m.node_tree.nodes;n.clear();L=m.node_tree.links
 tex=n.new('ShaderNodeTexImage');tex.image=bpy.data.images.load(str(O/f'view{i:02d}-private.jpg'),check_existing=True);tex.interpolation='Linear'
 em=n.new('ShaderNodeEmission');L.new(tex.outputs['Color'],em.inputs['Color']);out=n.new('ShaderNodeOutputMaterial');L.new(em.outputs[0],out.inputs['Surface']);mesh.materials.append(m)
old=[o for o in s.objects if o.type=='MESH' and any(m and m.name.startswith('1672 projected 407 east dusk') for m in o.data.materials)];old_hide={o.name:o.hide_render for o in old}
materials=[m for m in bpy.data.materials if m.use_nodes and m.name.startswith('1672 projected 407 east dusk')]
g=bpy.data.node_groups.new('1961 static measured skyline fallback gate','ShaderNodeTree');g.interface.new_socket(name='Hide fallback',in_out='OUTPUT',socket_type='NodeSocketFloat')
N,L=g.nodes,g.links;groupOut=N.new('NodeGroupOutput');pos=N.new('ShaderNodeNewGeometry').outputs['Position']
def vm(op,a,b):
 t=N.new('ShaderNodeVectorMath');t.operation=op
 for j,x in enumerate([a,b]):
  if hasattr(x,'node'):L.new(x,t.inputs[j])
  else:t.inputs[j].default_value=x
 return t.outputs['Value'] if op=='DOT_PRODUCT' else t.outputs['Vector']
def math(op,a,b):
 t=N.new('ShaderNodeMath');t.operation=op
 for j,x in enumerate([a,b]):
  if hasattr(x,'node'):L.new(x,t.inputs[j])
  else:t.inputs[j].default_value=float(x)
 return t.outputs[0]
def max2(a,b):return math('MAXIMUM',a,b)
def min2(a,b):return math('MINIMUM',a,b)
cover=[];skies=[]
for i in anchors:
 v=vm('SUBTRACT',pos,w(C[i]));dx=vm('DOT_PRODUCT',v,w(A[0]));dy=vm('DOT_PRODUCT',v,w(A[1]));z=vm('DOT_PRODUCT',v,w(A[2]))
 x=math('ADD',math('MULTIPLY',math('DIVIDE',dx,z),675/1200),.5);y=math('SUBTRACT',.22,math('MULTIPLY',math('DIVIDE',dy,z),675/700))
 comb=N.new('ShaderNodeCombineXYZ');L.new(x,comb.inputs['X']);L.new(y,comb.inputs['Y'])
 t=N.new('ShaderNodeTexImage');t.image=bpy.data.images.load(str(O/f'east-merged-fallback-mask{i}-private.png'),check_existing=True);t.image.colorspace_settings.name='Non-Color';t.interpolation='Closest';t.extension='CLIP';L.new(comb.outputs[0],t.inputs['Vector'])
 sep=N.new('ShaderNodeSeparateColor');L.new(t.outputs['Color'],sep.inputs[0]);red,green,blue=sep.outputs[0],sep.outputs[1],sep.outputs[2]
 d=math('MULTIPLY',blue,2200);front=math('LESS_THAN',z,math('ADD',d,35));valid=math('GREATER_THAN',z,300)
 cov=min2(min2(math('GREATER_THAN',red,.5),front),valid);cover.append(cov);skies.append(min2(math('GREATER_THAN',green,.5),valid))
zsep=N.new('ShaderNodeSeparateXYZ');L.new(pos,zsep.inputs[0]);high=math('GREATER_THAN',zsep.outputs['Z'],5)
covered=max2(max2(cover[0],cover[1]),cover[2]);sky2=math('GREATER_THAN',math('ADD',math('ADD',skies[0],skies[1]),skies[2]),1.5)
hide=min2(max2(covered,sky2),high);L.new(hide,groupOut.inputs[0])
records=[]
for m in materials:
 n=m.node_tree.nodes;l=m.node_tree.links;out=n.get('Material Output');original=out.inputs['Surface'].links[0].from_socket
 node=n.new('ShaderNodeGroup');node.node_tree=g;trans=n.new('ShaderNodeBsdfTransparent');mix=n.new('ShaderNodeMixShader')
 l.new(node.outputs[0],mix.inputs[0]);l.new(original,mix.inputs[1]);l.new(trans.outputs[0],mix.inputs[2]);records.append((m,out,original,mix))
s.render.resolution_x=1200;s.render.resolution_y=700;s.render.resolution_percentage=75;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.shift_x=0;cam.data.shift_y=(700*.78-350)/1200;cam.data.lens=36*675/1200
s.render.use_border=True;s.render.use_crop_to_border=True;s.render.border_min_x=0;s.render.border_max_x=1;s.render.border_min_y=1-564/700;s.render.border_max_y=1
s.cycles.samples=24;s.cycles.adaptive_threshold=.12;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='2048';s.render.use_persistent_data=False
rep={'limits':'Actual offline multi-anchor fixed-world cell test. Isolated hides old six material groups; gated keeps fallback except where training-coordinate coverage/front or multi-view certain sky indicates conflict, only above 5m. No view-dependent masks; no production save.','oldMeshUsers':len(old),'retainedCells':sum(len(o.data.polygons) for o in new),'views':[]}
for i in [45,60,73,85]:
 cam.location=w(C[i]);cam.rotation_euler=w(f).to_track_quat('-Z','Y').to_euler();bpy.context.view_layer.update()
 p=world_to_camera_view(s,cam,w(C[i]+1000*f));assert abs(p.x-.5)<1e-4 and abs(p.y-.22)<1e-4
 for label in ['isolated','gated']:
  for o in old:o.hide_render=True if label=='isolated' else old_hide[o.name]
  for m,out,original,mix in records:m.node_tree.links.new(mix.outputs[0] if label=='gated' else original,out.inputs['Surface'])
  bpy.context.view_layer.update();s.render.filepath=str(O/f'east{i}-merged-{label}-private.png');now=time.time();bpy.ops.render.render(write_still=True)
  rep['views'].append({'row':i,'variant':label,'seconds':time.time()-now});(O/'east-native-merged-render-public.json').write_text(json.dumps(rep,indent=2))
