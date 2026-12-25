"""Controlled CPU render experiment; plausible directional lamp distribution.
Same measured shade geometry, equal emitted light power, no fabricated observation.
Camera and physical scene unchanged. Auxiliary-pass OIDN denoising applied to
both variants identically to distinguish lighting from sampling artifacts.
"""
import bpy,json,math,sys,time,numpy as np
from pathlib import Path
from mathutils import Vector,Quaternion,Matrix
p=Path.cwd()/'quality-pilot-387';src=(p/'render_river_scene_448.py').read_text();exec(compile(src.split("qa=p/'river-scene-448'")[0],'shared_mode','exec'))
exec(compile((p/'mode_physical_switch_504.py').read_text(),'optional_mode','exec'))
qa=p/'night-lamp-542-actual';qa.mkdir(exist_ok=True)
mode_setup('night');apply_optional_mode('night',enable_near=True,enable_day_ground=True)
# Configure the same denoiser for both variants. Keep actual physical lighting.
s.render.use_persistent_data=True;s.cycles.use_denoising=False;s.cycles.samples=32;s.cycles.adaptive_threshold=.02;s.render.resolution_x=s.render.resolution_y=640;s.render.resolution_percentage=100
exec(compile((p/'actual_render_passes_417.py').read_text(),'actual_passes','exec'));outnodes=add_passes()
lamps=[o for o in bpy.data.objects if o.type=='LIGHT' and o.name.startswith('lamp light external')]
energy={o.name:o.data.energy for o in lamps};children=[]
for o in lamps:
 l=bpy.data.lights.new('542 inferred downward diffuse lamp','AREA');l.shape='DISK';l.size=.24;l.color=o.data.color;l.energy=0
 a=bpy.data.objects.new(l.name,l);s.collection.objects.link(a);a.location=o.location+Vector((0.,0.,-.018));a.rotation_euler=Vector((-.3,0.,-1.)).to_track_quat('-Z','Y').to_euler();children.append((o,a))
r=[]
arg=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []
cases=[(229.18,'east',0),(100.,'north',-1.0),(-160.,'east',1.0)]
if arg:cases=[cases[int(i)] for i in arg]
for z,head,offset in cases:
 x=float(np.interp(z,zv,xv))+offset;P=[x,gy(x,z)+1.65,z];q=refs[head];R=Quaternion(q['quatWXYZ']).to_matrix();cam=s.camera;cam.location=M@Vector(P);cam.rotation_euler=(M@R.transposed()@Matrix(((1,0,0),(0,-1,0),(0,0,-1)))).to_euler();cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36;cam.data.lens=36/(2*math.tan(math.radians(q['fov'])/2));cam.data.clip_end=5000
 for variant in ('baseline','directional'):
  for o,a in children:
   a.data.energy=energy[o.name]*.7 if variant=='directional' else 0.
   o.data.energy=energy[o.name]*.3 if variant=='directional' else energy[o.name]
  f=qa/f'{z:g}-{head}-lat{offset:g}-{variant}.png';s.render.filepath=str(f);pass_path(outnodes,qa/f.stem);t=time.time();bpy.ops.render.render(write_still=True);assert f.stat().st_size>10000
  r.append({'stationZ':z,'heading':head,'lateralOffsetM':offset,'variant':variant,'actualRender':True,'seconds':time.time()-t,'lampCount':len(lamps),'perLampEnergyW':energy[lamps[0].name],'samples':32,'resolution':[640,640],'limits':'Photometry inferred; equal model energy, no independent night foreground reference or quality claim.'});(qa/'report.json').write_text(json.dumps(r,indent=2));print(r[-1],flush=True)
