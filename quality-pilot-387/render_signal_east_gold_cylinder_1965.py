"""Actual physical gold curved tower trial. Common calibrated cylinder replaces
one geographically overlapping mapped block. Only measured-landmark fragments
within the bounded cylinder footprint are gated; all other city geometry remains.
Dusk photograph-based UV materials remain fixed to the curved shell.
"""
import bpy,numpy as np,json,time,math
from pathlib import Path
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-east-multiview-1958'
C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];A=np.load(O/'east-training-triangulation-private.npz')['A'];f=A[2];s=bpy.context.scene;cam=s.camera
fit=json.load(open(O/'east-gold-cylinder-fit-public.json'));cx,cz=fit['worldCenterXZ'];radius=fit['radiusMeters'];bottom,top=fit['estimatedVisibleFacadeHeightRange']
def w(p):return Vector((p[0],-p[2],p[1]))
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
obj=bpy.data.objects.new('1965 gold tower physical cylindrical facade',mesh);s.collection.objects.link(obj)
mat=bpy.data.materials.new('1965 native curved facade observed radiance');mat.use_nodes=True;n=mat.node_tree.nodes;n.clear();L=mat.node_tree.links
a=n.new('ShaderNodeTexImage');b=n.new('ShaderNodeTexImage');blend=n.new('ShaderNodeMixRGB');L.new(a.outputs['Color'],blend.inputs[1]);L.new(b.outputs['Color'],blend.inputs[2]);em=n.new('ShaderNodeEmission');L.new(blend.outputs['Color'],em.inputs['Color']);out=n.new('ShaderNodeOutputMaterial');L.new(em.outputs[0],out.inputs['Surface']);mesh.materials.append(mat)
textures=[bpy.data.images.load(str(O/f'east-gold-cylinder-radiance{i}-private.png'))for i in range(4)];a.image=b.image=textures[0]
centers=np.array([q['centerPosition'] for q in json.load(open(O/'east-gold-cylinder-texture-public.json'))['angularGroups']]);ax=centers[-1]-centers[0];ax/=np.linalg.norm(ax);stations=centers@ax
# Explicitly inferred low pedestal and narrow roof trim, only to join measured visible shell.
def physical(name,color,rough):
 m=bpy.data.materials.new(name);m.diffuse_color=(*color,1);m.use_nodes=True;p=m.node_tree.nodes.get('Principled BSDF');p.inputs['Base Color'].default_value=(*color,1);p.inputs['Roughness'].default_value=rough;return m
def cylinder(name,y0,y1,r,mat):
 bpy.ops.mesh.primitive_cylinder_add(vertices=128,radius=r,depth=y1-y0,location=(cx,-cz,(y0+y1)/2));o=bpy.context.object;o.name=name;o.data.materials.append(mat);return o
cylinder('1965 inferred gold tower low stone pedestal',-3.4,bottom,radius,physical('1965 inferred lower stone',(.11,.10,.085),.67))
cylinder('1965 inferred curved gold roof lip',top,top+1.7,radius*.985,physical('1965 inferred narrow roof metal',(.25,.18,.09),.42))
old=bpy.data.objects.get('solid east context 164970992');assert old is not None;old.hide_render=True
# One measured-landmarks mesh contains multiple photographed fragments. Copy its material
# and hide only fragments lying inside the actual fitted cylinder's local zone.
frag=bpy.data.objects.get('measured eastFacadeLandmarks');assert frag is not None
for slot in frag.material_slots:
 if not slot.material or not slot.material.use_nodes:continue
 mm=slot.material.copy();mm.name='1965 gold cylinder bounded duplicate gate '+slot.material.name;slot.material=mm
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
rep={'limits':'Actual physical curved facade trial. One mapped block hidden, duplicate fragments of measured eastFacadeLandmarks only within bounded physical cylinder zone. Low pedestal and roof lip inferred. No production save.','replacedMappedBlock':old.name,'facadeQuads':len(mesh.polygons),'views':[]}
for i in [45,60,73,85]:
 cam.location=w(C[i]);cam.rotation_euler=w(f).to_track_quat('-Z','Y').to_euler()
 t=float(C[i]@ax);k=int(np.clip(np.searchsorted(stations,t)-1,0,2));q=float(np.clip((t-stations[k])/(stations[k+1]-stations[k]),0,1));q=q*q*(3-2*q);a.image=textures[k];b.image=textures[k+1];blend.inputs[0].default_value=q
 bpy.context.view_layer.update();p=world_to_camera_view(s,cam,w(C[i]+1000*f));assert abs(p.x-.5)<1e-4 and abs(p.y-.22)<1e-4
 s.render.filepath=str(O/f'east{i}-gold-cylinder-private.png');now=time.time();bpy.ops.render.render(write_still=True);rep['views'].append({'row':i,'firstGroup':k,'mix':q,'seconds':time.time()-now});(O/'east-gold-cylinder-render-public.json').write_text(json.dumps(rep,indent=2))
