"""Verify exact selected physical two-tower geometry with native mode colors.
Source cameras and regions fixed from existing geometry; whole reserve excluded."""
import bpy,json,numpy as np,sys,time,hashlib
from pathlib import Path
from mathutils import Matrix,Vector
mode=sys.argv[-1];assert mode in ('day','night')
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-east-multiview-1958'
D=J/('signal-native-day-1696' if mode=='day' else 'signal-native-night-1695')
s=bpy.context.scene;cam=s.camera
SOURCE=O/'signal-dusk-stairwell-two-towers-selected-1974.blend'
names=['1971 refined Shanghai Tower physical shell','1971 refined inferred crown inward closure','1972 refined physical World Financial Center true aperture']
with bpy.data.libraries.load(str(SOURCE),link=False) as (src,dst):
 assert all(name in src.objects for name in names);dst.objects=names
new=dst.objects
records=[]
for ob,key in zip(new,['tower','crown','swfc']):
 s.collection.objects.link(ob);ob.hide_render=True
 vertices=np.array([ob.matrix_world@v.co for v in ob.data.vertices],dtype='<f4')
 records.append({'object':ob.name,'vertices':len(vertices),'polygons':len(ob.data.polygons),'worldVertexSHA256':hashlib.sha256(vertices.tobytes()).hexdigest()})
def material(key,rgb=None):
 m=bpy.data.materials.new(f'1977 {mode} {key} native or explicitly inferred radiance');m.use_nodes=True;n=m.node_tree.nodes;n.clear();L=m.node_tree.links;em=n.new('ShaderNodeEmission');out=n.new('ShaderNodeOutputMaterial');L.new(em.outputs[0],out.inputs['Surface'])
 if rgb is None:
  tex=n.new('ShaderNodeTexImage');tex.image=bpy.data.images.load(str(O/(f'east-{mode}-swfc-original-native-private.png' if key=='swfc' else f'east-{mode}-{key}-silhouette-native-private.png')));L.new(tex.outputs['Color'],em.inputs['Color'])
 else:
  c=np.array(rgb)/255.;c=np.where(c<=.04045,c/12.92,((c+.055)/1.055)**2.4);em.inputs['Color'].default_value=(*c,1.)
 return m
new[0].data.materials[0]=material('tower')
new[1].data.materials[0]=material('crown', [105,112,120] if mode=='day' else [25,32,44])
new[2].data.materials[0]=material('swfc')
new[2].data.materials[1]=material('portal reveal', [114,125,137] if mode=='day' else [25,36,54])
def make_gate(ob,regions):
 for i,slot in enumerate(ob.material_slots):
  oldm=slot.material;mm=oldm.copy();mm.name=f'1977 {mode} old overlay gate {ob.name}';n=mm.node_tree.nodes;L=mm.node_tree.links;out=next(x for x in n if x.type=='OUTPUT_MATERIAL' and x.is_active_output);old=out.inputs['Surface'].links[0].from_socket;pos=n.new('ShaderNodeNewGeometry');sep=n.new('ShaderNodeSeparateXYZ');L.new(pos.outputs['Position'],sep.inputs[0]);comb=n.new('ShaderNodeCombineXYZ');L.new(sep.outputs[0],comb.inputs[0]);L.new(sep.outputs[1],comb.inputs[1])
  def math(op,x,y):
   node=n.new('ShaderNodeMath');node.operation=op
   for j,v in enumerate([x,y]):
    if hasattr(v,'node'):L.new(v,node.inputs[j])
    else:node.inputs[j].default_value=float(v)
   return node.outputs[0]
  mask=None
  for center,h in regions:
   z=math('GREATER_THAN',sep.outputs['Z'],h)
   if center:
    dist=n.new('ShaderNodeVectorMath');dist.operation='DISTANCE';L.new(comb.outputs[0],dist.inputs[0]);dist.inputs[1].default_value=(center[0],-center[1],0.)
    z=math('MULTIPLY',z,math('LESS_THAN',dist.outputs['Value'],95.))
   mask=z if mask is None else math('MAXIMUM',mask,z)
  tr=n.new('ShaderNodeBsdfTransparent');mi=n.new('ShaderNodeMixShader');L.new(mask,mi.inputs[0]);L.new(old,mi.inputs[1]);L.new(tr.outputs[0],mi.inputs[2]);L.new(mi.outputs[0],out.inputs['Surface'])
  yield slot,oldm,mm
gates=list(make_gate(bpy.data.objects['measured upperLandmarks'],[([1441.44,470.43],198.53),([1684.72,347.81],259.85)]))+list(make_gate(bpy.data.objects['Shanghai Tower physical lower shell'],[(None,198.53)]))
rows=json.load(open(D/('day-source-camera-private.json' if mode=='day' else 'night-source-camera-private.json')))['rows']
calibrated=json.load(open(O/'east-pearl-external-mode-camera-private.json'));reserved=[n for n in (['day-north-color'] if mode=='day' else ['owner-night-01','owner-night-03']) if n in calibrated]
orig=(cam.location.copy(),cam.rotation_euler.copy(),cam.data.lens,cam.data.sensor_width,cam.data.sensor_fit,cam.data.shift_x,cam.data.shift_y)
settings={k:getattr(s.render,k)for k in ['resolution_x','resolution_y','resolution_percentage','pixel_aspect_x','pixel_aspect_y','use_border','use_crop_to_border','border_min_x','border_max_x','border_min_y','border_max_y','use_simplify','use_persistent_data','filepath']}
cycles={k:getattr(s.cycles,k)for k in ['samples','adaptive_threshold','use_denoising','texture_limit_render','use_light_tree']}
world=(s.world.cycles.sampling_method,s.world.cycles.sample_map_resolution)
s.cycles.samples=24;s.cycles.adaptive_threshold=.12;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='2048';s.render.use_persistent_data=False
plan=[]
for name in reserved:
 q=calibrated[name];W,H=q['W'],q['H'];fx,fy,cx,cy=[q[k] for k in ('fx','fy','cx','cy')]
 R=np.array([q[k] for k in ('rightBlender','downBlender','forwardBlender')]);C=np.array(q['centerBlender'])
 regions={}
 for ob in [new[0],new[2]]:
  P=np.array([ob.matrix_world@v.co for v in ob.data.vertices]);p=(P-C)@R.T;p=p[p[:,2]>0];pix=p[:,:2]/p[:,2:]*[fx,fy]+[cx,cy]
  lo=np.maximum(np.floor(pix.min(0)-2).astype(int),0);hi=np.minimum(np.ceil(pix.max(0)+2).astype(int),[W,H])
  if np.all(hi>lo):regions[ob.name]=[int(x)for x in [*lo,*hi]]
 if not regions:continue
 bounds=np.array(list(regions.values()));lo=np.maximum(bounds[:,:2].min(0)-25,0);hi=np.minimum(bounds[:,2:].max(0)+25,[W,H]);x,y,X,Y=map(int,[*lo,*hi])
 cam.location=Vector(C);cam.rotation_euler=Matrix(np.column_stack([R[0],-R[1],-R[2]])).to_euler();cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.lens=36*fx/W;cam.data.shift_x=(W/2-cx)/W;cam.data.shift_y=(cy-H/2)/W
 s.render.pixel_aspect_x=1;s.render.pixel_aspect_y=fx/fy;s.render.resolution_x=W;s.render.resolution_y=H;s.render.resolution_percentage=100;s.render.use_border=True;s.render.use_crop_to_border=True;s.render.border_min_x=x/W;s.render.border_max_x=X/W;s.render.border_min_y=1-Y/H;s.render.border_max_y=1-y/H
 view={'name':name,'crop':[x,y,X,Y],'nativeSize':[W,H],'geometryRegions':regions,'renders':[]}
 for variant in ['prior','native']:
  enabled=variant=='native'
  for ob in new:ob.hide_render=not enabled
  for slot,old,mm in gates:slot.material=mm if enabled else old
  bpy.context.view_layer.update();s.render.filepath=str(O/f'{name}-two-towers-pose-conditioned-{variant}-reserve-private.png');t=time.time();bpy.ops.render.render(write_still=True);view['renders'].append({'variant':variant,'seconds':time.time()-t});print('RESERVE',name,variant,[x,y,X,Y],flush=True)
 plan.append(view)
(O/f'east-two-towers-{mode}-pose-conditioned-report-public.json').write_text(json.dumps({'geometry':records,'views':plan,'limits':'Exact dusk physical meshes with native source atlas with silhouette alignment and recovered original night WFC; existing mode lower sections retained, unmeasured crown and aperture reveal explicitly inferred. Pose-conditioned source camera from separate non-target Pearl sphere controls. No Shanghai Tower/WFC color used in fitting; not unchanged whole-photo pose evaluation.'},indent=2))
# save candidates only, after restoring exact initial settings.
cam.location,cam.rotation_euler,cam.data.lens,cam.data.sensor_width,cam.data.sensor_fit,cam.data.shift_x,cam.data.shift_y=orig
for k,v in settings.items():setattr(s.render,k,v)
for k,v in cycles.items():setattr(s.cycles,k,v)
s.world.cycles.sampling_method,s.world.cycles.sample_map_resolution=world
for ob in new:ob.hide_render=False
for slot,old,mm in gates:slot.material=mm
s['1977 two tower mode trial']='Same selected physical dusk shell meshes. Actual mode-specific textures and inferred closure; independent validation required.'
bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/f'signal-{mode}-two-towers-pose-conditioned-1979-trial.blend'))
