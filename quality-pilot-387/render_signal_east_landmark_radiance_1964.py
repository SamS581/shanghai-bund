"""Actual offline trial of individually registered coherent upper facade planes.
Five landmark upper skins are static, with exact SWFC aperture. Lower skyline
and all other physical objects remain unchanged. Old overlapping geometry is
masked in fixed training world coordinates, only at compatible depth.
"""
import bpy,numpy as np,json,time
from pathlib import Path
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-east-multiview-1958'
C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];A=np.load(O/'east-training-triangulation-private.npz')['A'];f=A[2];s=bpy.context.scene;cam=s.camera
def w(p):return Vector((p[0],-p[2],p[1]))
D=np.load(O/'east-direct-landmark53-private.npz');P=D['position'];vert=P[:,[0,2,1]].copy();vert[:,1]*=-1
mesh=bpy.data.meshes.new('1964 direct physical landmark surfaces');mesh.from_pydata(vert.tolist(),[],D['triangles'].tolist());mesh.update()
uv=mesh.uv_layers.new(name='Fixed primary training atlas');vi=np.empty(len(mesh.loops),np.int32);mesh.loops.foreach_get('vertex_index',vi);uv.data.foreach_set('uv',D['uv'][vi].ravel())
o=bpy.data.objects.new('1964 direct upper landmark physical planes',mesh);s.collection.objects.link(o)
mask=bpy.data.images.load(str(O/'east-direct-landmark-mask53-private.png'));mask.colorspace_settings.name='Non-Color'
m=bpy.data.materials.new('1964 fixed native landmark radiance');m.use_nodes=True;n=m.node_tree.nodes;n.clear();L=m.node_tree.links
atlasA=n.new('ShaderNodeTexImage');atlasB=n.new('ShaderNodeTexImage');atlasMix=n.new('ShaderNodeMixRGB')
groupImages=[bpy.data.images.load(str(O/f'east-direct-landmark-radiance-group{i}-private.png')) for i in range(4)]
consensus=bpy.data.images.load(str(O/'east-direct-landmark-consensus-private.png'));atlasA.image=atlasB.image=consensus
L.new(atlasA.outputs['Color'],atlasMix.inputs[1]);L.new(atlasB.outputs['Color'],atlasMix.inputs[2]);em=n.new('ShaderNodeEmission');L.new(atlasMix.outputs['Color'],em.inputs['Color'])
centers=np.array([x['centerPosition'] for x in json.load(open(O/'east-direct-landmark-radiance-public.json'))['groups']]);axis=centers[-1]-centers[0];axis/=np.linalg.norm(axis);stations=centers@axis
gate=n.new('ShaderNodeTexImage');gate.image=mask;gate.interpolation='Linear';sep=n.new('ShaderNodeSeparateColor');L.new(gate.outputs['Color'],sep.inputs[0])
trans=n.new('ShaderNodeBsdfTransparent');mix=n.new('ShaderNodeMixShader');L.new(sep.outputs[0],mix.inputs[0]);L.new(trans.outputs[0],mix.inputs[1]);L.new(em.outputs[0],mix.inputs[2]);out=n.new('ShaderNodeOutputMaterial');L.new(mix.outputs[0],out.inputs['Surface']);mesh.materials.append(m)
g=bpy.data.node_groups.new('1964 static compatible-depth landmark gate','ShaderNodeTree');g.interface.new_socket(name='Hide fallback',in_out='OUTPUT',socket_type='NodeSocketFloat')
N,L=g.nodes,g.links;groupOut=N.new('NodeGroupOutput');pos=N.new('ShaderNodeNewGeometry').outputs['Position']
def vm(op,a,b):
 t=N.new('ShaderNodeVectorMath');t.operation=op
 for j,x in enumerate([a,b]):
  if hasattr(x,'node'):L.new(x,t.inputs[j])
  else:t.inputs[j].default_value=x
 return t.outputs['Value'] if op=='DOT_PRODUCT' else t.outputs['Vector']
def math(op,a,b=None):
 t=N.new('ShaderNodeMath');t.operation=op
 for j,x in enumerate([a,b]):
  if x is None:continue
  if hasattr(x,'node'):L.new(x,t.inputs[j])
  else:t.inputs[j].default_value=float(x)
 return t.outputs[0]
v=vm('SUBTRACT',pos,w(C[53]));dx=vm('DOT_PRODUCT',v,w(A[0]));dy=vm('DOT_PRODUCT',v,w(A[1]));z=vm('DOT_PRODUCT',v,w(A[2]))
x=math('ADD',math('MULTIPLY',math('DIVIDE',dx,z),675/1200),.5);y=math('SUBTRACT',.22,math('MULTIPLY',math('DIVIDE',dy,z),675/700));comb=N.new('ShaderNodeCombineXYZ');L.new(x,comb.inputs['X']);L.new(y,comb.inputs['Y'])
tex=N.new('ShaderNodeTexImage');tex.image=mask;tex.interpolation='Linear';tex.extension='CLIP';L.new(comb.outputs[0],tex.inputs['Vector']);sep=N.new('ShaderNodeSeparateColor');L.new(tex.outputs['Color'],sep.inputs[0]);red,green,blue=sep.outputs[0],sep.outputs[1],sep.outputs[2]
depth=math('MULTIPLY',blue,2200);compatible=math('LESS_THAN',math('ABSOLUTE',math('SUBTRACT',z,depth)),160);valid=math('GREATER_THAN',z,300)
hide=math('MULTIPLY',math('MAXIMUM',red,green),math('MULTIPLY',compatible,valid));L.new(hide,groupOut.inputs[0])
materials=[m for m in bpy.data.materials if m.use_nodes and m.name.startswith('1672 projected 407 east dusk')]
for m in materials:
 n=m.node_tree.nodes;l=m.node_tree.links;out=n.get('Material Output');original=out.inputs['Surface'].links[0].from_socket
 node=n.new('ShaderNodeGroup');node.node_tree=g;trans=n.new('ShaderNodeBsdfTransparent');mix=n.new('ShaderNodeMixShader')
 l.new(node.outputs[0],mix.inputs[0]);l.new(original,mix.inputs[1]);l.new(trans.outputs[0],mix.inputs[2]);l.new(mix.outputs[0],out.inputs['Surface'])
s.render.resolution_x=1200;s.render.resolution_y=700;s.render.resolution_percentage=75;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.shift_x=0;cam.data.shift_y=(700*.78-350)/1200;cam.data.lens=36*675/1200;s.render.use_border=True;s.render.use_crop_to_border=True;s.render.border_min_x=0;s.render.border_max_x=1;s.render.border_min_y=1-564/700;s.render.border_max_y=1
s.cycles.samples=24;s.cycles.adaptive_threshold=.12;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='2048';s.render.use_persistent_data=False
rep={'limits':'Same fixed direct landmark geometry, native multi-view UV atlas radiance; angular interpolation chooses two consecutive training camera group textures without changing geometry. Fixed consensus diagnostic. Fixed common physical upper landmark skins, only five training-shape qualified surfaces. Old fallback compatible-depth mask static in source53 world frame; no runtime camera dependence. Production not saved.','triangles':len(mesh.polygons),'views':[]}
for i in [45,60,73,85]:
 cam.location=w(C[i]);cam.rotation_euler=w(f).to_track_quat('-Z','Y').to_euler();bpy.context.view_layer.update();p=world_to_camera_view(s,cam,w(C[i]+1000*f));assert abs(p.x-.5)<1e-4 and abs(p.y-.22)<1e-4
 for variant in ['angular','consensus']:
  if variant=='consensus' and i in [60,85]:continue
  if variant=='angular':
   q=float(C[i]@axis);k=int(np.clip(np.searchsorted(stations,q)-1,0,2));t=float(np.clip((q-stations[k])/(stations[k+1]-stations[k]),0,1));t=t*t*(3-2*t);atlasA.image=groupImages[k];atlasB.image=groupImages[k+1];atlasMix.inputs[0].default_value=t
  else:k=-1;t=0;atlasA.image=atlasB.image=consensus;atlasMix.inputs[0].default_value=0
  bpy.context.view_layer.update();s.render.filepath=str(O/f'east{i}-radiance-{variant}-private.png');now=time.time();bpy.ops.render.render(write_still=True);rep['views'].append({'row':i,'variant':variant,'firstGroup':k,'mix':t,'seconds':time.time()-now});(O/'east-direct-landmark-radiance-render-public.json').write_text(json.dumps(rep,indent=2))
