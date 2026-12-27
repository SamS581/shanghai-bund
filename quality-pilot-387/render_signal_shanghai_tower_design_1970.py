"""Real offline same-camera test of architect-informed Shanghai Tower shell.
Candidate upper shell attaches to existing lower ring; only compatible spatial
region in old upperLandmarks mesh is suppressed. Actual native dusk color
from training photos is fixed to real world surface; no final reserve fitting."""
import bpy,numpy as np,json,time,sys
from pathlib import Path
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-east-multiview-1958';C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];A=np.load(O/'east-training-triangulation-private.npz')['A'];f=A[2];s=bpy.context.scene;cam=s.camera
D=np.load(O/'east-shanghai-tower-designed-geometry-private.npz');P=D['points'];U=D['uv'];anchors=D['anchors'];h,w0=P.shape[:2];p=np.load(O/'east-shanghai-tower-crown-fit-private.npz')['p'];center=p[:2]
def w(p):return Vector((p[0],-p[2],p[1]))
verts=np.array([w(q)for q in P.reshape(-1,3)]);uvs=U.reshape(-1,2);faces=[]
for j in range(h-1):
 for i in range(w0-1):
  b=j*w0+i;faces.append((b,b+w0,b+w0+1,b+1))
mesh=bpy.data.meshes.new('1970 actual architect-inspired upper Shanghai Tower shell');mesh.from_pydata(verts.tolist(),[],faces);mesh.update()
uv=mesh.uv_layers.new(name='Fixed physical twisting shell UV');vi=np.empty(len(mesh.loops),np.int32);mesh.loops.foreach_get('vertex_index',vi);uv.data.foreach_set('uv',np.float32(uvs[vi]).ravel())
ob=bpy.data.objects.new('1970 fitted twisting Shanghai Tower upper shell',mesh);s.collection.objects.link(ob)
for q in mesh.polygons:q.use_smooth=True
mat=bpy.data.materials.new('1970 actual native dusk radiance on twisting tower');mat.use_nodes=True;n=mat.node_tree.nodes;n.clear();L=mat.node_tree.links
a=n.new('ShaderNodeTexImage');b=n.new('ShaderNodeTexImage');mix=n.new('ShaderNodeMixRGB');L.new(a.outputs['Color'],mix.inputs[1]);L.new(b.outputs['Color'],mix.inputs[2]);em=n.new('ShaderNodeEmission');L.new(mix.outputs['Color'],em.inputs['Color']);out=n.new('ShaderNodeOutputMaterial');L.new(em.outputs[0],out.inputs['Surface']);mesh.materials.append(mat)
images=[bpy.data.images.load(str(O/f'east-shanghai-tower-designed-radiance{i}-private.png'))for i in range(4)];a.image=b.image=images[0]
# Closed physical top; crown cut-back shape modeled separately from body,
# upper inward-facing glazing only visible substantially above promenade.
roofP=P[-1,:-1];roofCenter=roofP.mean(0);roofCenter[1]-=5
cap=bpy.data.meshes.new('1970 inferred crown closure');cap.from_pydata([w(q)for q in roofP]+[w(roofCenter)],[],[(i,(i+1)%len(roofP),len(roofP))for i in range(len(roofP))]);cap.update();roof=bpy.data.objects.new('1970 inferred crown inward closure',cap);s.collection.objects.link(roof)
rm=bpy.data.materials.new('1970 inferred dark crown enclosure');rm.use_nodes=True;bs=rm.node_tree.nodes.get('Principled BSDF');bs.inputs['Base Color'].default_value=(.08,.105,.13,1);bs.inputs['Roughness'].default_value=.38;bs.inputs['Metallic'].default_value=.5;cap.materials.append(rm)
# A single original measured mesh contains several city landmarks. Copy and
# gate only the old Shanghai Tower fragment region; no other object hidden.
frag=bpy.data.objects['measured upperLandmarks'];records=[]
for i,slot in enumerate(frag.material_slots):
 orig=slot.material;mm=orig.copy();mm.name='1970 compatible Shanghai Tower upper fragment gate';n=mm.node_tree.nodes;L=mm.node_tree.links;out=n.get('Material Output');old=out.inputs['Surface'].links[0].from_socket;pos=n.new('ShaderNodeNewGeometry');sep=n.new('ShaderNodeSeparateXYZ');L.new(pos.outputs['Position'],sep.inputs[0]);comb=n.new('ShaderNodeCombineXYZ');L.new(sep.outputs[0],comb.inputs['X']);L.new(sep.outputs[1],comb.inputs['Y']);dist=n.new('ShaderNodeVectorMath');dist.operation='DISTANCE';L.new(comb.outputs[0],dist.inputs[0]);dist.inputs[1].default_value=(float(center[0]),-float(center[1]),0.)
 def mathnode(op,x,y):
  t=n.new('ShaderNodeMath');t.operation=op
  for j,v in enumerate((x,y)):
   if hasattr(v,'node'):L.new(v,t.inputs[j])
   else:t.inputs[j].default_value=float(v)
  return t.outputs[0]
 mask=mathnode('MULTIPLY',mathnode('LESS_THAN',dist.outputs['Value'],95.),mathnode('GREATER_THAN',sep.outputs['Z'],308.5))
 tr=n.new('ShaderNodeBsdfTransparent');mi=n.new('ShaderNodeMixShader');L.new(mask,mi.inputs[0]);L.new(old,mi.inputs[1]);L.new(tr.outputs[0],mi.inputs[2]);L.new(mi.outputs[0],out.inputs['Surface']);records.append((i,orig,mm))
s.render.resolution_x=2400;s.render.resolution_y=1400;s.render.resolution_percentage=100;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.shift_x=0;cam.data.shift_y=(1400*.78-700)/2400;cam.data.lens=36*1350/2400;s.render.use_border=True;s.render.use_crop_to_border=True
s.cycles.samples=24;s.cycles.adaptive_threshold=.12;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='2048';s.render.use_persistent_data=False
rep={'limits':'Actual offline same-camera upper tower shell vs CP955 selected baseline. Fixed architect-informed inferred shell with actual calibrated native dusk image color; prior lower shell unchanged; only local upper fragment gated. Crop extents from candidate geometry, not reference color. No final production save.','shellQuads':len(mesh.polygons),'gatedOldObject':frag.name,'gateRadiusM':95,'gateMinHeight':308.5,'views':[]}
def setup(pos):
 q=float((pos-C[64])@A[0]);k=int(np.clip(np.searchsorted(anchors,q)-1,0,2));t=float(np.clip((q-anchors[k])/(anchors[k+1]-anchors[k]),0,1));t=t*t*(3-2*t);a.image=images[k];b.image=images[k+1];mix.inputs[0].default_value=t;return k,t
rows=[45,60,73,85] if len(sys.argv)<2 or '--novel' not in sys.argv else [52,64,70,82]
for row in rows:
 cam.location=w(C[row]);cam.rotation_euler=w(f).to_track_quat('-Z','Y').to_euler();co=(P.reshape(-1,3)-C[row])@A.T;pix=co[:,:2]/co[:,2,None]*1350+[1200-.5,1092-.5]
 x,y=np.maximum(np.floor(pix.min(0)-38).astype(int),0);X,Y=np.minimum(np.ceil(pix.max(0)+38).astype(int),[2400,1400]);crop=[int(q)for q in [x,y,X,Y]]
 s.render.border_min_x=x/2400;s.render.border_max_x=X/2400;s.render.border_min_y=1-Y/1400;s.render.border_max_y=1-y/1400
 for variant in ['prior','designed']:
  ob.hide_render=roof.hide_render=variant=='prior'
  for i,orig,mm in records:frag.material_slots[i].material=orig if variant=='prior' else mm
  k,t=setup(C[row]);bpy.context.view_layer.update();pt=world_to_camera_view(s,cam,w(C[row]+1000*f));assert abs(pt.x-.5)<1e-4 and abs(pt.y-.22)<1e-4
  s.render.filepath=str(O/f'east-tower{row}-{variant}-private.png');now=time.time();bpy.ops.render.render(write_still=True)
  rep['views'].append({'row':row,'variant':variant,'crop':crop,'angularAnchor':k,'mix':t,'seconds':time.time()-now});(O/('east-shanghai-tower-designed-novel-render-public.json'if '--novel' in sys.argv else 'east-shanghai-tower-designed-render-public.json')).write_text(json.dumps(rep,indent=2))
