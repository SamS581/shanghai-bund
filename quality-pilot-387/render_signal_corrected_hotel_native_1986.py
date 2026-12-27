"""Evaluate connected source-corrected hotel geometry with fresh native
shaft textures and optional physically located photographic crown faces.
Actual reserve source cameras excluded from all new color/geometry fit."""
import bpy,numpy as np,json,time
from pathlib import Path
from mathutils import Vector,Matrix
O=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';rows=json.load(open(O/'hotel-wall-reserve-camera-private.json'));s=bpy.context.scene;cam=s.camera;rep=json.load(open(O/'hotel-corrected-wall-bake-public.json'))
pairs=[];crown=[]
def w(v):return Vector((v[0],-v[2],v[1]))
for key,r in rep['faces'].items():
 ob=s.objects[f"1760 fixed supported hotel wall [{key.replace('-',', ')}]"];old=ob.data.materials[0];new=old.copy();new.name='1986 source corrected native hotel '+key;node=next(n for n in new.node_tree.nodes if n.type=='TEX_IMAGE');node.image=bpy.data.images.load(str(O/f'hotel-corrected-wall-{key}-new-native-private.png'));node.interpolation='Linear';node.extension='CLIP';ob.data.materials[0]=new;pairs.append((ob,old,new))
for k in range(3):
 key=f'crown-{k}';q=np.load(O/f'hotel-crown-{key}-visibility-private.npz');v=q['vertices'];N=q['normal'];# mm-scale offset to prevent coplanar z fighting
 me=bpy.data.meshes.new('1986 corrected crown native plane '+key);me.from_pydata([w(p+N*.018)for p in v],[],[(0,1,2,3)]);me.update();uv=me.uv_layers.new(name='Native source crown UV')
 for i,xy in enumerate([(0,0),(1,0),(1,1),(0,1)]):uv.data[i].uv=xy
 m=bpy.data.materials.new('1986 actual source supported upper crown '+key);m.use_nodes=True;n=m.node_tree.nodes;n.clear();L=m.node_tree.links;t=n.new('ShaderNodeTexImage');t.image=bpy.data.images.load(str(O/f'hotel-crown-{key}-native-private.png'));t.extension='CLIP';e=n.new('ShaderNodeEmission');L.new(t.outputs['Color'],e.inputs['Color']);tr=n.new('ShaderNodeBsdfTransparent');mix=n.new('ShaderNodeMixShader');L.new(t.outputs['Alpha'],mix.inputs[0]);L.new(tr.outputs[0],mix.inputs[1]);L.new(e.outputs[0],mix.inputs[2]);out=n.new('ShaderNodeOutputMaterial');L.new(mix.outputs[0],out.inputs['Surface']);me.materials.append(m);o=bpy.data.objects.new('1986 actual upper crown native face '+key,me);s.collection.objects.link(o);crown.append(o)
# Retain exact earlier crop extent from old and horizontal geometry,
# with source-corrected roof contained within it. Fixed areas for all.
P=[]
for f in O.glob('hotel-connected-warp-*-private.npz'):
 q=np.load(f)
 for k in ['oldVertices','newVertices']:
  v=q[k];P.extend((v[v[:,2]>=32][:,[0,2,1]]*np.array([1,1,-1])).tolist())
P=np.array(P);orig=(cam.location.copy(),cam.rotation_euler.copy(),cam.data.lens,cam.data.sensor_width,cam.data.sensor_fit,cam.data.shift_x,cam.data.shift_y);settings={k:getattr(s.render,k)for k in ['resolution_x','resolution_y','resolution_percentage','use_border','use_crop_to_border','border_min_x','border_max_x','border_min_y','border_max_y','use_simplify','use_persistent_data','filepath']};cycles={k:getattr(s.cycles,k)for k in ['samples','adaptive_threshold','use_denoising','texture_limit_render','use_light_tree']};world=(s.world.cycles.sampling_method,s.world.cycles.sample_map_resolution)
s.cycles.samples=24;s.cycles.adaptive_threshold=.12;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='2048';s.render.use_persistent_data=False;s.render.resolution_x=1800;s.render.resolution_y=1200;s.render.resolution_percentage=50;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.shift_x=cam.data.shift_y=0
views=[]
for i in [64,66,85]:
 q=rows[str(i)];C=np.array(q['centerMap']);A=np.array(q['frame']);K=np.array(q['K']);cam.location=w(C);v=np.array([w(x)for x in A]);cam.rotation_euler=Matrix(np.column_stack([v[0],-v[1],-v[2]])).to_euler();cam.data.lens=36*K[0,0]/1800;z=(P-C)@A.T;uv=(z[:,:2]/z[:,2,None]*K[0,0]+K[:2,2])*.5;x,y=np.maximum(np.floor(uv.min(0)-16).astype(int),0);X,Y=np.minimum(np.ceil(uv.max(0)+16).astype(int),[900,600]);s.render.use_border=s.render.use_crop_to_border=True;s.render.border_min_x=x/900;s.render.border_max_x=X/900;s.render.border_min_y=1-Y/600;s.render.border_max_y=1-y/600
 for on in [False,True]:
  for o in crown:o.hide_render=not on
  bpy.context.view_layer.update();label='shaft-crown'if on else'shaft-only';s.render.filepath=str(O/f'hotel-corrected-native-reserve{i}-{label}-private.png');t0=time.time();bpy.ops.render.render(write_still=True);views.append({'wholePhotoReserve':i,'crop':list(map(int,[x,y,X,Y])),'variant':label,'seconds':time.time()-t0})
# Walking view, actual scene. Crown kept visible until selection decision.
q=rows['66'];C=np.array(q['centerMap']);A=np.array(q['frame']);s.render.use_border=s.render.use_crop_to_border=False;s.render.resolution_x=650;s.render.resolution_y=430;s.render.resolution_percentage=100;cam.data.lens=31;deps=bpy.context.evaluated_depsgraph_get();start=w(C);dr=Vector((0,0,-1));ground=None
for k in range(25):
 h,l,n,ix,o,ma=s.ray_cast(deps,start,dr,distance=10)
 if not h:break
 if n.z>.7 and l.z<C[1]-.25 and 'guard'not in o.name.lower():ground=float(l.z);break
 start=l+dr*.01
assert ground is not None
cam.location=w(C);cam.location.z=ground+1.65;d=w(A[2]);d.z=.02;cam.rotation_euler=d.to_track_quat('-Z','Y').to_euler();bpy.context.view_layer.update();s.render.filepath=str(O/'hotel-corrected-native-eye66-private.png');bpy.ops.render.render(write_still=True)
cam.location,cam.rotation_euler,cam.data.lens,cam.data.sensor_width,cam.data.sensor_fit,cam.data.shift_x,cam.data.shift_y=orig
for k,v in settings.items():setattr(s.render,k,v)
for k,v in cycles.items():setattr(s.cycles,k,v)
s.world.cycles.sampling_method,s.world.cycles.sample_map_resolution=world
(O/'hotel-corrected-native-render-public.json').write_text(json.dumps({'limits':'Source-corrected connected whole hotel geometry; three actual original panorama shaft textures and three estimated inset upper crown faces with source corroborated color. No reserved photos used in fit; crown candidate tested separately.','shaftTextures':len(pairs),'sourceCrownFaces':len(crown),'views':views},indent=2));bpy.context.preferences.filepaths.save_version=0;bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-dusk-corrected-hotel-native-1986-trial.blend'))
