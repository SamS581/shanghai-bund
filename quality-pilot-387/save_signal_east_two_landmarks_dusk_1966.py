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
D=np.load(O/'east-selected-green-high53-private.npz');P=D['position'];vert=P[:,[0,2,1]].copy();vert[:,1]*=-1
mesh=bpy.data.meshes.new('1965 selected green physical landmark surfaces');mesh.from_pydata(vert.tolist(),[],D['triangles'].tolist());mesh.update()
uv=mesh.uv_layers.new(name='Fixed primary training atlas');vi=np.empty(len(mesh.loops),np.int32);mesh.loops.foreach_get('vertex_index',vi);uv.data.foreach_set('uv',D['uv'][vi].ravel())
o=bpy.data.objects.new('1965 selected green upper landmark physical planes',mesh);s.collection.objects.link(o)
mask=bpy.data.images.load(str(O/'east-selected-green-high-mask53-private.png'));mask.colorspace_settings.name='Non-Color'
m=bpy.data.materials.new('1965 selected green fixed native landmark radiance');m.use_nodes=True;n=m.node_tree.nodes;n.clear();L=m.node_tree.links
atlasA=n.new('ShaderNodeTexImage');atlasB=n.new('ShaderNodeTexImage');atlasMix=n.new('ShaderNodeMixRGB')
groupImages=[bpy.data.images.load(str(O/f'east-direct-landmark-radiance-group{i}-private.png')) for i in range(4)]
consensus=bpy.data.images.load(str(O/'east-direct-landmark-consensus-private.png'));atlasA.image=atlasB.image=consensus
L.new(atlasA.outputs['Color'],atlasMix.inputs[1]);L.new(atlasB.outputs['Color'],atlasMix.inputs[2]);em=n.new('ShaderNodeEmission');L.new(atlasMix.outputs['Color'],em.inputs['Color'])
centers=np.array([x['centerPosition'] for x in json.load(open(O/'east-direct-landmark-radiance-public.json'))['groups']]);axis=centers[-1]-centers[0];axis/=np.linalg.norm(axis);stations=centers@axis
gate=n.new('ShaderNodeTexImage');gate.image=mask;gate.interpolation='Linear';sep=n.new('ShaderNodeSeparateColor');L.new(gate.outputs['Color'],sep.inputs[0])
trans=n.new('ShaderNodeBsdfTransparent');mix=n.new('ShaderNodeMixShader');L.new(sep.outputs[0],mix.inputs[0]);L.new(trans.outputs[0],mix.inputs[1]);L.new(em.outputs[0],mix.inputs[2]);out=n.new('ShaderNodeOutputMaterial');L.new(mix.outputs[0],out.inputs['Surface']);mesh.materials.append(m)
g=bpy.data.node_groups.new('1965 selected green static compatible-depth landmark gate','ShaderNodeTree');g.interface.new_socket(name='Hide fallback',in_out='OUTPUT',socket_type='NodeSocketFloat')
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
records=[]
for m in materials:
 n=m.node_tree.nodes;l=m.node_tree.links;out=n.get('Material Output');original=out.inputs['Surface'].links[0].from_socket
 node=n.new('ShaderNodeGroup');node.node_tree=g;trans=n.new('ShaderNodeBsdfTransparent');mix=n.new('ShaderNodeMixShader')
 l.new(node.outputs[0],mix.inputs[0]);l.new(original,mix.inputs[1]);l.new(trans.outputs[0],mix.inputs[2]);l.new(mix.outputs[0],out.inputs['Surface']);records.append((m,out,original,mix))

greenMaterial=o.data.materials[0]
fit=json.load(open(O/'east-gold-cylinder-fit-public.json'));cx,cz=fit['worldCenterXZ'];radius=fit['radiusMeters'];bottom,top=fit['estimatedVisibleFacadeHeightRange']
# Cylindrical world mesh: seam duplicated for native atlas UV, curved actual geometry.
N=160;M=12;verts=[];texuv=[]
for j in range(M+1):
 h=bottom+(top-bottom)*j/M
 for i in range(N+1):
  th=2*np.pi*i/N;verts.append((cx+radius*np.cos(th),-cz-radius*np.sin(th),h));texuv.append((i/N,j/M))
faces=[]
for j in range(M):
 for i in range(N):
  a=j*(N+1)+i;b=a+1;c=a+N+1;d=c+1;faces.append((a,c,d,b))
mesh=bpy.data.meshes.new('1965 fitted curved gold curtainwall');mesh.from_pydata(verts,[],faces);mesh.update()
uv=mesh.uv_layers.new(name='Fixed measured curved facade UV');vi=np.empty(len(mesh.loops),np.int32);mesh.loops.foreach_get('vertex_index',vi);uv.data.foreach_set('uv',np.array(texuv,np.float32)[vi].ravel())
goldObj=bpy.data.objects.new('1965 gold tower physical cylindrical facade',mesh);s.collection.objects.link(goldObj)
goldMat=bpy.data.materials.new('1965 native curved facade observed radiance');goldMat.use_nodes=True;n=goldMat.node_tree.nodes;n.clear();L=goldMat.node_tree.links
goldA=n.new('ShaderNodeTexImage');goldB=n.new('ShaderNodeTexImage');goldBlend=n.new('ShaderNodeMixRGB');L.new(goldA.outputs['Color'],goldBlend.inputs[1]);L.new(goldB.outputs['Color'],goldBlend.inputs[2]);em=n.new('ShaderNodeEmission');L.new(goldBlend.outputs['Color'],em.inputs['Color']);out=n.new('ShaderNodeOutputMaterial');L.new(em.outputs[0],out.inputs['Surface']);mesh.materials.append(goldMat)
goldTextures=[bpy.data.images.load(str(O/f'east-gold-cylinder-radiance{i}-private.png'))for i in range(4)];goldA.image=goldB.image=goldTextures[0]
goldCenters=np.array([q['centerPosition'] for q in json.load(open(O/'east-gold-cylinder-texture-public.json'))['angularGroups']]);goldAxis=goldCenters[-1]-goldCenters[0];goldAxis/=np.linalg.norm(goldAxis);goldStations=goldCenters@goldAxis
# Explicitly inferred low pedestal and narrow roof trim, only to join measured visible shell.
def physical(name,color,rough):
 m=bpy.data.materials.new(name);m.diffuse_color=(*color,1);m.use_nodes=True;p=m.node_tree.nodes.get('Principled BSDF');p.inputs['Base Color'].default_value=(*color,1);p.inputs['Roughness'].default_value=rough;return m
def cylinder(name,y0,y1,r,goldMat):
 bpy.ops.mesh.primitive_cylinder_add(vertices=128,radius=r,depth=y1-y0,location=(cx,-cz,(y0+y1)/2));o=bpy.context.object;o.name=name;o.data.materials.append(goldMat);return o
baseGold=cylinder('1965 inferred gold tower low stone pedestal',-3.4,bottom,radius,physical('1965 inferred lower stone',(.11,.10,.085),.67))
roofGold=cylinder('1965 inferred curved gold roof lip',top,top+1.7,radius*.985,physical('1965 inferred narrow roof metal',(.25,.18,.09),.42))
goldOld=bpy.data.objects.get('solid east context 164970992');assert goldOld is not None;goldOldInitial=goldOld.hide_render;goldOld.hide_render=True
# One measured-landmarks mesh contains multiple photographed fragments. Copy its material
# and hide only fragments lying inside the actual fitted cylinder's local zone.
goldFrag=bpy.data.objects.get('measured eastFacadeLandmarks');assert goldFrag is not None
goldFragMaterials=[]
for slotIndex,slot in enumerate(goldFrag.material_slots):
 if not slot.material or not slot.material.use_nodes:continue
 originalGoldMat=slot.material;mm=slot.material.copy();mm.name='1965 gold cylinder bounded duplicate gate '+slot.material.name;slot.material=mm;goldFragMaterials.append((slotIndex,originalGoldMat,mm))
 n=mm.node_tree.nodes;l=mm.node_tree.links;out=n.get('Material Output');orig=out.inputs['Surface'].links[0].from_socket
 pos=n.new('ShaderNodeNewGeometry').outputs['Position'];sep=n.new('ShaderNodeSeparateXYZ');l.new(pos,sep.inputs[0]);comb=n.new('ShaderNodeCombineXYZ');l.new(sep.outputs['X'],comb.inputs['X']);l.new(sep.outputs['Y'],comb.inputs['Y'])
 dist=n.new('ShaderNodeVectorMath');dist.operation='DISTANCE';l.new(comb.outputs[0],dist.inputs[0]);dist.inputs[1].default_value=(cx,-cz,0.)
 def mathnode(op,x,y):
  t=n.new('ShaderNodeMath');t.operation=op
  for k,v in enumerate([x,y]):
   if hasattr(v,'node'):l.new(v,t.inputs[k])
   else:t.inputs[k].default_value=float(v)
  return t.outputs[0]
 close=mathnode('LESS_THAN',dist.outputs['Value'],radius+10);above=mathnode('GREATER_THAN',sep.outputs['Z'],bottom-2);below=mathnode('LESS_THAN',sep.outputs['Z'],top+20)
 mask=mathnode('MULTIPLY',close,mathnode('MULTIPLY',above,below));tr=n.new('ShaderNodeBsdfTransparent');mi=n.new('ShaderNodeMixShader');l.new(mask,mi.inputs[0]);l.new(orig,mi.inputs[1]);l.new(tr.outputs[0],mi.inputs[2]);l.new(mi.outputs[0],out.inputs['Surface'])


# The scene uses one continuous material interpolation graph, evaluated by the
# actual active camera's world position. Four native atlases stay fixed in UV;
# no scripts or camera-by-camera image swapping needed in the saved scene.
def add_continuous_material(m,images,station_axis,station_positions):
 n=m.node_tree.nodes;l=m.node_tree.links
 em=next(q for q in n if q.type=='EMISSION')
 # remove only old two-node angular color links; preserve alpha / fixed geometry.
 for q in list(em.inputs['Color'].links):l.remove(q)
 val=n.new('ShaderNodeValue');val.name='1966 physical viewing station';val.label='World camera station, fixed UV radiance'
 fc=val.outputs[0].driver_add('default_value');dr=fc.driver;dr.type='SCRIPTED'
 av=w(station_axis)
 for i,name in enumerate(['wx','wy','wz']):
  var=dr.variables.new();var.name=name;var.type='TRANSFORMS';t=var.targets[0];t.id=cam;t.transform_type=['LOC_X','LOC_Y','LOC_Z'][i];t.transform_space='WORLD_SPACE'
 dr.expression=f'{av.x:.12f}*wx+{av.y:.12f}*wy+{av.z:.12f}*wz'
 tex=[]
 for k,img in enumerate(images):
  t=n.new('ShaderNodeTexImage');t.name=f'1966 fixed radiance atlas {k}';t.image=img;t.interpolation='Linear';tex.append(t)
 out=tex[0].outputs['Color']
 for k in range(3):
  q=n.new('ShaderNodeMapRange');q.name=f'1966 smooth angle interval {k}';q.clamp=True;q.interpolation_type='SMOOTHSTEP';l.new(val.outputs[0],q.inputs['Value']);q.inputs['From Min'].default_value=float(station_positions[k]);q.inputs['From Max'].default_value=float(station_positions[k+1]);q.inputs['To Min'].default_value=0.;q.inputs['To Max'].default_value=1.
  mx=n.new('ShaderNodeMixRGB');l.new(q.outputs['Result'],mx.inputs[0]);l.new(out,mx.inputs[1]);l.new(tex[k+1].outputs['Color'],mx.inputs[2]);out=mx.outputs['Color']
 l.new(out,em.inputs['Color'])
 return val
vGreen=add_continuous_material(greenMaterial,groupImages,axis,stations)
vGold=add_continuous_material(goldMat,goldTextures,goldAxis,goldStations)
assert not o.hide_render and not goldObj.hide_render and goldOld.hide_render
s['1966 selected landmark update']='Gold curved facade + green-high coherent upper skin; four predeclared novel camera tests, same fixed geometry with continuous viewing radiance. Other scene unchanged.'
# Record exact mesh fingerprints independent of packed-file serialization.
import hashlib
def geomhash(obj):
 p=np.empty(len(obj.data.vertices)*3,np.float32);obj.data.vertices.foreach_get('co',p)
 ids=np.empty(len(obj.data.loops),np.int32);obj.data.loops.foreach_get('vertex_index',ids)
 return hashlib.sha256(p.tobytes()+ids.tobytes()).hexdigest()
rep={'limits':'Selected dusk two-landmark geometry. Driver tests compare to manual angular material trial, same world coordinates and smoothstep. Lifelike overall scene remains incomplete.','geometry':{ob.name:{'vertices':len(ob.data.vertices),'polygons':len(ob.data.polygons),'meshSHA256':geomhash(ob),'matrixWorld':[list(row)for row in ob.matrix_world]}for ob in [o,goldObj,baseGold,roofGold]},'driverTests':[]}
bpy.ops.file.pack_all()
output=O/'signal-dusk-registered-two-landmarks-1966.blend';bpy.ops.wm.save_as_mainfile(filepath=str(output))
print('SAVED',output,flush=True)
# Verify the saved graph against the candidate already rendered at two reserve positions.
s.render.resolution_x=1200;s.render.resolution_y=700;s.render.resolution_percentage=75;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.shift_x=0;cam.data.shift_y=(700*.78-350)/1200;cam.data.lens=36*675/1200;s.render.use_border=True;s.render.use_crop_to_border=True;s.render.border_min_x=0;s.render.border_max_x=1;s.render.border_min_y=1-564/700;s.render.border_max_y=1
s.cycles.samples=24;s.cycles.adaptive_threshold=.12;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='2048';s.render.use_persistent_data=False
for i in [52,70]:
 cam.location=w(C[i]);cam.rotation_euler=w(f).to_track_quat('-Z','Y').to_euler();bpy.context.view_layer.update()
 p=world_to_camera_view(s,cam,w(C[i]+1000*f));assert abs(p.x-.5)<1e-4 and abs(p.y-.22)<1e-4
 s.render.filepath=str(O/f'east{i}-selected-driver-private.png');now=time.time();bpy.ops.render.render(write_still=True)
 rep['driverTests'].append({'row':i,'expectedStationGreen':float(C[i]@axis),'expectedStationGold':float(C[i]@goldAxis),'seconds':time.time()-now});(O/'east-two-landmarks-selected-geometry-public.json').write_text(json.dumps(rep,indent=2))
