"""Actual prior/new fixed facade atlas comparison at three completely
reserved original-panorama cameras; preserve physical geometry and
existing material behavior. Save only a candidate for evaluation."""
import bpy,numpy as np,json,time
from pathlib import Path
from mathutils import Vector,Matrix
O=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';rows=json.load(open(O/'hotel-wall-reserve-camera-private.json'));s=bpy.context.scene;cam=s.camera;r=json.load(open(O/'hotel-native-wall-bake-public.json'));pairs=[];worldVerts=[]
def w(v):return Vector((v[0],-v[2],v[1]))
for key,rec in r['faces'].items():
 ob=s.objects[rec.get('name',f"1760 fixed supported hotel wall [{key.replace('-',', ')}]")];old=ob.data.materials[0];new=old.copy();new.name='1985 higher native hotel atlas '+key
 oldnode=next(n for n in new.node_tree.nodes if n.type=='TEX_IMAGE');oldnode.image=bpy.data.images.load(str(O/f'hotel-wall-{key}-new-native-private.png'));oldnode.interpolation='Linear';oldnode.extension='CLIP';coherent=old.copy();coherent.name='1985 coherent native hotel atlas '+key;node=next(n for n in coherent.node_tree.nodes if n.type=='TEX_IMAGE');node.image=bpy.data.images.load(str(O/f'hotel-wall-{key}-coherent-native-private.png'));node.interpolation='Linear';node.extension='CLIP';pairs.append((ob,old,new,coherent));worldVerts.extend([np.array([v[0],v[2],-v[1]]) for v in [ob.matrix_world@q.co for q in ob.data.vertices]])
P=np.array(worldVerts);orig=(cam.location.copy(),cam.rotation_euler.copy(),cam.data.lens,cam.data.sensor_width,cam.data.sensor_fit,cam.data.shift_x,cam.data.shift_y);settings={k:getattr(s.render,k)for k in ['resolution_x','resolution_y','resolution_percentage','use_border','use_crop_to_border','border_min_x','border_max_x','border_min_y','border_max_y','use_simplify','use_persistent_data','filepath']};cycles={k:getattr(s.cycles,k)for k in ['samples','adaptive_threshold','use_denoising','texture_limit_render','use_light_tree']};world=(s.world.cycles.sampling_method,s.world.cycles.sample_map_resolution)
s.cycles.samples=24;s.cycles.adaptive_threshold=.12;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='2048';s.render.use_persistent_data=False;s.render.resolution_x=1800;s.render.resolution_y=1200;s.render.resolution_percentage=100;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.shift_x=cam.data.shift_y=0
views=[]
for i in [64,66,85]:
 q=rows[str(i)];C=np.array(q['centerMap']);A=np.array(q['frame']);K=np.array(q['K']);cam.location=w(C);frame=np.array([w(v)for v in A]);cam.rotation_euler=Matrix(np.column_stack([frame[0],-frame[1],-frame[2]])).to_euler();cam.data.lens=36*K[0,0]/1800
 co=(P-C)@A.T;uv=(co[:,:2]/co[:,2,None]*K[0,0]+K[:2,2]);x,y=np.maximum(np.floor(uv.min(0)-14).astype(int),0);X,Y=np.minimum(np.ceil(uv.max(0)+14).astype(int),[1800,1200]);s.render.use_border=s.render.use_crop_to_border=True;s.render.border_min_x=x/1800;s.render.border_max_x=X/1800;s.render.border_min_y=1-Y/1200;s.render.border_max_y=1-y/1200
 for label in ['prior','multi','coherent']:
  for ob,old,new,coherent in pairs:ob.data.materials[0]={'prior':old,'multi':new,'coherent':coherent}[label]
  bpy.context.view_layer.update();s.render.filepath=str(O/f'hotel-native-wall-reserve{i}-{label}-private.png');t=time.time();bpy.ops.render.render(write_still=True);views.append({'wholePhotoReserve':i,'crop':list(map(int,[x,y,X,Y])),'variant':label,'seconds':time.time()-t})
# Actual walking-height broad context in source direction.
q=rows['66'];C=np.array(q['centerMap']);A=np.array(q['frame']);s.render.use_border=s.render.use_crop_to_border=False;s.render.resolution_x=880;s.render.resolution_y=580;s.render.resolution_percentage=100;cam.data.lens=31;deps=bpy.context.evaluated_depsgraph_get();start=w(C);dr=Vector((0,0,-1));z=None
for k in range(25):
 h,l,n,ix,o,ma=s.ray_cast(deps,start,dr,distance=10)
 if not h:break
 if n.z>.7 and l.z<C[1]-.25 and 'guard'not in o.name.lower():z=float(l.z);break
 start=l+dr*.01
assert z is not None
cam.location=w(C);cam.location.z=z+1.65;d=w(A[2]);d.z=.02;cam.rotation_euler=d.to_track_quat('-Z','Y').to_euler();bpy.context.view_layer.update();s.render.filepath=str(O/'hotel-native-wall-eye66-private.png');bpy.ops.render.render(write_still=True)
cam.location,cam.rotation_euler,cam.data.lens,cam.data.sensor_width,cam.data.sensor_fit,cam.data.shift_x,cam.data.shift_y=orig
for k,v in settings.items():setattr(s.render,k,v)
for k,v in cycles.items():setattr(s.cycles,k,v)
s.world.cycles.sampling_method,s.world.cycles.sample_map_resolution=world
(O/'hotel-native-wall-render-public.json').write_text(json.dumps({'limits':'New native texture on exact previously selected physical wall quads, source reserves not used in fitting. Actual full native crop and walking-height view.','updatedWalls':len(pairs),'views':views},indent=2));bpy.context.preferences.filepaths.save_version=0;bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-dusk-native-hotel-wall-1985-trial.blend'))
