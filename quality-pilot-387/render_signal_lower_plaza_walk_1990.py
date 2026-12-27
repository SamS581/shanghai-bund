"""Actual walking-height view from upper promenade into lower plaza; same
camera for candidate/prior. Optional source calibration reserve not used."""
import bpy,numpy as np,json,sys,time
from pathlib import Path
from mathutils import Vector
O=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';Q=np.load(O/'local-canopy-calibrated-private.npz');C,A,K=Q['C'],Q['frame'],Q['K'];s=bpy.context.scene;cam=s.camera;mode=sys.argv[-1];i=int(sys.argv[-2])
def w(v):return Vector((v[0],-v[2],v[1]))
start=w(C[i]);dr=Vector((0,0,-1));ground=None;deps=bpy.context.evaluated_depsgraph_get()
for j in range(25):
 hit,h,n,ix,o,ma=s.ray_cast(deps,start,dr,distance=10)
 if not hit:break
 if n.z>.7 and h.z<C[i,1]-.25 and 'guard'not in o.name.lower():ground=float(h.z);break
 start=h+dr*.01
assert ground is not None;cam.location=w(C[i]);cam.location.z=ground+1.65
g=np.load(O/'lower-plaza-visibility-native-private.npz');v=g['materialKind']>0;target=w([np.median(g['gridX'][v]),np.median(g['actualHeight'][v])+1.,np.median(g['gridZ'][v])])
# Optional rail-adjacent still-walkable view, validated on actual deck.
if mode.endswith('edge'):
 v=target-cam.location;v.z=0;v.normalize();original=cam.location.copy()
 for dist in [.35,.70,1.05,1.40,1.75]:
  waist=original.copy();waist.z=ground+.8;hit,l,n,ix,o,ma=s.ray_cast(deps,waist,v,distance=dist+.40)
  if hit:break
  c=original+v*dist;hit,l,n,ix,o,ma=s.ray_cast(deps,c,Vector((0,0,-1)),distance=2.2)
  if not hit or n.z<.75 or abs(l.z-ground)>.15:break
  cam.location=c;cam.location.z=l.z+1.65
direction=target-cam.location;cam.rotation_euler=direction.to_track_quat('-Z','Y').to_euler();cam.data.lens=28;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.shift_x=cam.data.shift_y=0
s.cycles.samples=24;s.cycles.adaptive_threshold=.12;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='512';s.render.use_persistent_data=False;s.render.resolution_x=650;s.render.resolution_y=430;s.render.resolution_percentage=100;s.render.use_border=s.render.use_crop_to_border=False
s.render.filepath=str(O/f'lower-plaza-walk{i}-{mode}-private.png');t=time.time();bpy.ops.render.render(write_still=True);print('WALK',mode,i,time.time()-t,flush=True)
