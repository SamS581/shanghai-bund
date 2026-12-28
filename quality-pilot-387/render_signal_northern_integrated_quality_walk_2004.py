"""Actual physical eye-height walking viewpoints on supported route near the
newly measured guard. No source pixels rendered as backdrop."""
import bpy,numpy as np,json,sys,runpy
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';i=int(sys.argv[-2]);tag=sys.argv[-1];Q=np.load(R.parent/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');C=Q['C'];D=json.loads((R/'mid-balcony-curved-rail-fit-private.json').read_text());s=bpy.context.scene;cam=s.camera;deps=bpy.context.evaluated_depsgraph_get();W=lambda q:Vector((q[0],-q[2],q[1]));p=C[i];loc=W(p)+Vector((0,0,2.));g=None
for _ in range(35):
 hit,l,n,ix,o,ma=s.ray_cast(deps,loc,Vector((0,0,-1)),distance=12)
 if not hit:break
 if n.z>.65 and any(k in o.name.lower()for k in ('upper path','upper promenade','upper deck','promenade paving')):g=l;break
 loc=l+Vector((0,0,-.025))
assert g is not None,(i,'no physical walk support');cam.location=g+Vector((0,0,1.65));fit=json.load(open(R/'northern-context-wide-roof-fit-private.json'));target=Vector(np.asarray(fit['front']).mean(0));direction=target-cam.location;direction.z=-.055*direction.length;cam.rotation_euler=direction.to_track_quat('-Z','Y').to_euler()
cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.lens=25;cam.data.shift_x=cam.data.shift_y=0
s.cycles.samples=48;s.cycles.adaptive_threshold=.10;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True
s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_persistent_data=False;s.render.resolution_x=650;s.render.resolution_y=488;s.render.resolution_percentage=100;s.render.use_border=s.render.use_crop_to_border=False

if tag=='mapped-gap-trimmed':
 r=runpy.run_path(str(Path.cwd()/'quality-pilot-387/build_signal_mapped_bank_trimmed_gap_2004.py'))['build']()
 print(json.dumps({k:v for k,v in r.items()if k!='placements'}),flush=True)
s.render.filepath=str(R/f'northern-context-full-walk{i}-{tag}-private.png');bpy.ops.render.render(write_still=True)
