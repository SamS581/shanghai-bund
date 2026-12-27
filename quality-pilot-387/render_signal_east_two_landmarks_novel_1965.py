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

s.render.resolution_x=1200;s.render.resolution_y=700;s.render.resolution_percentage=75;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.shift_x=0;cam.data.shift_y=(700*.78-350)/1200;cam.data.lens=36*675/1200;s.render.use_border=True;s.render.use_crop_to_border=True;s.render.border_min_x=0;s.render.border_max_x=1;s.render.border_min_y=1-564/700;s.render.border_max_y=1
s.cycles.samples=24;s.cycles.adaptive_threshold=.12;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='2048';s.render.use_persistent_data=False
rep={'limits':'Preselected green-high upper facade and physically fitted gold cylinder, new completely withheld camera rows, current baseline and candidate. No other geometry changed. Same fixed direct landmark geometry, native multi-view UV atlas radiance; angular interpolation chooses two consecutive training camera group textures without changing geometry. Fixed consensus diagnostic. Fixed common physical upper landmark skins, only five training-shape qualified surfaces. Old fallback compatible-depth mask static in source53 world frame; no runtime camera dependence. Production not saved.','triangles':len(mesh.polygons),'views':[]}
for i in [52,64,70,82]:
 cam.location=w(C[i]);cam.rotation_euler=w(f).to_track_quat('-Z','Y').to_euler();bpy.context.view_layer.update();p=world_to_camera_view(s,cam,w(C[i]+1000*f));assert abs(p.x-.5)<1e-4 and abs(p.y-.22)<1e-4
 for variant in ['current','two-landmarks-selected']:
  o.hide_render=variant=='current'
  goldObj.hide_render=baseGold.hide_render=roofGold.hide_render=variant=='current';goldOld.hide_render=goldOldInitial if variant=='current' else True
  for k,origGold,copyGold in goldFragMaterials:goldFrag.material_slots[k].material=origGold if variant=='current' else copyGold
  for m,out,original,mix in records:m.node_tree.links.new(original if variant=='current' else mix.outputs[0],out.inputs['Surface'])
  if variant=='two-landmarks-selected':
   q=float(C[i]@axis);k=int(np.clip(np.searchsorted(stations,q)-1,0,2));t=float(np.clip((q-stations[k])/(stations[k+1]-stations[k]),0,1));t=t*t*(3-2*t);atlasA.image=groupImages[k];atlasB.image=groupImages[k+1];atlasMix.inputs[0].default_value=t
  else:k=-1;t=0;atlasA.image=atlasB.image=consensus;atlasMix.inputs[0].default_value=0
  gq=float(C[i]@goldAxis);gk=int(np.clip(np.searchsorted(goldStations,gq)-1,0,2));gt=float(np.clip((gq-goldStations[gk])/(goldStations[gk+1]-goldStations[gk]),0,1));gt=gt*gt*(3-2*gt);goldA.image=goldTextures[gk];goldB.image=goldTextures[gk+1];goldBlend.inputs[0].default_value=gt
  bpy.context.view_layer.update();s.render.filepath=str(O/f'east{i}-{variant}-private.png');now=time.time();bpy.ops.render.render(write_still=True);rep['views'].append({'row':i,'variant':variant,'firstGroup':k,'mix':t,'seconds':time.time()-now});(O/'east-two-landmarks-novel-render-public.json').write_text(json.dumps(rep,indent=2))

# Render two actual walking-height translations along the promenade with this selected
# field; other scenery and physical geometry in the background remain intact.
s.render.use_border=False;s.render.use_crop_to_border=False;s.render.resolution_x=1000;s.render.resolution_y=700;s.render.resolution_percentage=100;cam.data.shift_x=cam.data.shift_y=0;cam.data.lens=26
cam_axis=C[65]-C[63];cam_axis[1]=0;cam_axis/=np.linalg.norm(cam_axis)
for j,pt in enumerate([C[64].copy(),C[64]+4*cam_axis]):
 deps=bpy.context.evaluated_depsgraph_get();heights=[];names=[]
 for du,dv in [(0,0),(.28,0),(-.28,0),(0,.28),(0,-.28)]:
  origin=w(pt);origin.x+=du;origin.y+=dv;origin.z+=3
  hit,loc,normal,idx,obj,mat=s.ray_cast(deps,origin,Vector((0,0,-1)),distance=15)
  if hit and normal.z>.55 and loc.z<pt[1]-1.0:heights.append(loc.z);names.append(obj.name)
 assert len(heights)>=3,(heights,names)
 ground=float(np.median(heights));cam.location=w(pt);cam.location.z=ground+1.65;cam.rotation_euler=w(f).to_track_quat('-Z','Y').to_euler()
 coord=float(pt@axis);k=int(np.clip(np.searchsorted(stations,coord)-1,0,2));t=float(np.clip((coord-stations[k])/(stations[k+1]-stations[k]),0,1));t=t*t*(3-2*t);atlasA.image=groupImages[k];atlasB.image=groupImages[k+1];atlasMix.inputs[0].default_value=t
 gq=float(pt@goldAxis);gk=int(np.clip(np.searchsorted(goldStations,gq)-1,0,2));gt=float(np.clip((gq-goldStations[gk])/(goldStations[gk+1]-goldStations[gk]),0,1));gt=gt*gt*(3-2*gt);goldA.image=goldTextures[gk];goldB.image=goldTextures[gk+1];goldBlend.inputs[0].default_value=gt
 bpy.context.view_layer.update();s.render.filepath=str(O/f'east-two-landmarks-walk{j}-private.png');now=time.time();bpy.ops.render.render(write_still=True)
 rep['views'].append({'walkingTranslationIndex':j,'groundHeightWorld':ground,'groundHits':names,'eyeHeightMeters':1.65,'seconds':time.time()-now});(O/'east-two-landmarks-novel-render-public.json').write_text(json.dumps(rep,indent=2))
