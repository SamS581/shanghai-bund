"""Compare earlier selected mode to new native landmark modes using camera poses
and entirely separate whole-photo reserves recovered from previous evidence.
Bounds defined exclusively by selected geometry, not test appearance."""
import bpy,json,numpy as np,sys,time
from pathlib import Path
from mathutils import Matrix,Vector
mode,variant=sys.argv[-2:];assert mode in ('day','night') and variant in ('prior','native')
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493'
O=J/'signal-east-multiview-1958';D=J/('signal-native-day-1696' if mode=='day' else 'signal-native-night-1695')
rows=json.load(open(D/('day-source-camera-private.json' if mode=='day' else 'night-source-camera-private.json')))['rows']
names=['day-north-color'] if mode=='day' else ['owner-night-01','owner-night-03']
scene=bpy.context.scene;cam=scene.camera
scene.cycles.samples=24;scene.cycles.adaptive_threshold=.12;scene.cycles.use_denoising=False;scene.world.cycles.sampling_method='MANUAL';scene.world.cycles.sample_map_resolution=512;scene.cycles.use_light_tree=True;scene.render.use_simplify=True;scene.cycles.texture_limit_render='2048';scene.render.use_persistent_data=False
for name in names:
 q=next(r for r in rows if r['name']==name);W,H=q['W'],q['H'];fx,fy,cx,cy=[q[k] for k in ('fx','fy','cx','cy')]
 R=np.array([q[k] for k in ('rightBlender','downBlender','forwardBlender')]);C=np.array(q['centerBlender'])
 plan=O/f'{name}-mode-reserve-crop-public.json'
 if variant=='native':
  regions={}
  for obname in ('1965 gold tower physical cylindrical facade','1965 selected green upper landmark physical planes'):
   o=bpy.data.objects[obname];P=np.array([o.matrix_world@v.co for v in o.data.vertices]);p=(P-C)@R.T;p=p[p[:,2]>0]
   pix=p[:,:2]/p[:,2:]*[fx,fy]+[cx,cy]
   lo=np.maximum(np.floor(pix.min(0)-2).astype(int),0);hi=np.minimum(np.ceil(pix.max(0)+2).astype(int),[W,H])
   if np.all(hi>lo):regions[obname]=[int(x)for x in [*lo,*hi]]
  bounds=np.array(list(regions.values()));lo=np.maximum(bounds[:,:2].min(0)-30,0);hi=np.minimum(bounds[:,2:].max(0)+30,[W,H])
  crop=[int(x)for x in [*lo,*hi]]
  plan.write_text(json.dumps({'name':name,'crop':crop,'nativeSize':[W,H],'geometryRegions':regions,'limits':'Previously reserved whole source, fixed world geometry regions. No held-out imagery used to derive camera or ROI at this step.'},indent=2))
 else:crop=json.load(open(plan))['crop']
 x,y,X,Y=crop
 cam.location=Vector(C);cam.rotation_euler=Matrix(np.column_stack([R[0],-R[1],-R[2]])).to_euler();cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.lens=36*fx/W
 cam.data.shift_x=(W/2-cx)/W;cam.data.shift_y=(cy-H/2)/W
 scene.render.pixel_aspect_x=1;scene.render.pixel_aspect_y=fx/fy
 scene.render.resolution_x=W;scene.render.resolution_y=H;scene.render.resolution_percentage=100;scene.render.use_border=True;scene.render.use_crop_to_border=True
 scene.render.border_min_x=x/W;scene.render.border_max_x=X/W;scene.render.border_min_y=1-Y/H;scene.render.border_max_y=1-y/H
 bpy.context.view_layer.update();scene.render.filepath=str(O/f'{name}-mode-{variant}-reserve-private.png');t=time.time();bpy.ops.render.render(write_still=True);print('RESERVE',name,variant,crop,time.time()-t,flush=True)
