"""Actual calibrated whole-photo reserve 64/66 comparison and walking-height.
No evaluation photos feed source colors or geometry."""
import bpy,numpy as np,json,time,sys
from pathlib import Path
from mathutils import Vector,Matrix
O=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';Q=np.load(O/'local-canopy-calibrated-private.npz');C,A,K=Q['C'],Q['frame'],Q['K'];s=bpy.context.scene;cam=s.camera
i=int(sys.argv[-2]);mode=sys.argv[-1];ob=bpy.data.objects['1990 lower plaza calibrated observed surface'];m=bpy.data.materials.get('1990 lower plaza observed alpha and physical mix');tex=m.node_tree.nodes['Source consensus atlas'] if m else None
def w(v):return Vector((v[0],-v[2],v[1]))
s.cycles.samples=24;s.cycles.adaptive_threshold=.12;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='512';s.render.use_persistent_data=False;s.render.resolution_x=1800;s.render.resolution_y=1200;s.render.resolution_percentage=50;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.shift_x=cam.data.shift_y=0;cam.data.lens=36*K[0,0]/1800;cam.location=w(C[i]);frame=np.array([w(v)for v in A]);cam.rotation_euler=Matrix(np.column_stack([frame[0],-frame[1],-frame[2]])).to_euler()
# Fixed source-independent crop spans lower right plaza. For eye height
# same known upper walking surface and 1.65 m camera.
box=[390,320,900,600] if i==64 else [440,340,900,600]
if mode.startswith('eye'):
 s.render.use_border=s.render.use_crop_to_border=False;s.render.resolution_x=650;s.render.resolution_y=430;s.render.resolution_percentage=100;cam.data.lens=31;deps=bpy.context.evaluated_depsgraph_get()
 start=w(C[i]);dr=Vector((0,0,-1));z=None
 for j in range(25):
  hit,h,n,ix,o,ma=s.ray_cast(deps,start,dr,distance=10)
  if not hit:break
  if n.z>.7 and h.z<C[i,1]-.25 and 'guard'not in o.name.lower():z=float(h.z);break
  start=h+dr*.01
 assert z is not None;cam.location=w(C[i]);cam.location.z=z+1.65;direction=w(A[2]);direction.z=.02;cam.rotation_euler=direction.to_track_quat('-Z','Y').to_euler()
 variants=[mode[4:]]
else:
 x,y,X,Y=box;s.render.use_border=s.render.use_crop_to_border=True;s.render.border_min_x=x/900;s.render.border_max_x=X/900;s.render.border_min_y=1-Y/600;s.render.border_max_y=1-y/600
 variants=['prior','actual','alternate'] if mode=='all' else (['pbr','scan'] if mode=='pbrs' else [mode])
rec=[]
for v in variants:
 ob.hide_render=v=='prior'
 if v in ['actual','alternate']:
  ob.data.materials[0]=m;tex.image=bpy.data.images['lower-plaza-'+v+'-observed-private.png']
 elif v=='pbr':ob.data.materials[0]=bpy.data.materials['1990 lower plaza inferred PBR pavers']
 elif v=='scan':ob.data.materials[0]=bpy.data.materials['1990 lower plaza CC0 scanned PBR pavers']
 elif v in ['hybrid','soft']:ob.data.materials[0]=bpy.data.materials['1990 lower plaza scanned and observed dusk hybrid']
 bpy.context.view_layer.update();kind='eye' if mode.startswith('eye') else 'reserve';s.render.filepath=str(O/f'lower-plaza-{kind}{i}-{v}-private.png');a=time.time();bpy.ops.render.render(write_still=True);rec.append({'wholePhotoReserve':i,'variant':v,'kind':kind,'crop':box if kind=='reserve' else None,'seconds':time.time()-a})
(O/f'lower-plaza-render-{i}-{mode}-public.json').write_text(json.dumps({'views':rec},indent=2))
