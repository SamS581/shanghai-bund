"""Actual corrected three-region source-backed deck with separate strict
translated walking and whole-photo reference views. Source sky candidate can
be enabled; previous selected global scenes are not edited."""
import bpy,numpy as np,json,sys,runpy
from pathlib import Path
from mathutils import Vector,Matrix
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';root=Path.cwd()/'quality-pilot-387';B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);s=bpy.context.scene;c=s.camera;s.frame_set(85)
mode=sys.argv[sys.argv.index('--')+1];assert mode in ('prior','sky','sky-water-v2')
for stem in ('refined_deck','landward','proxy_cleanup','next_refined_deck','next_proxy_cleanup','third_refined_deck'):runpy.run_path(str(root/f'build_signal_original_corridor_{stem}_2004.py'))['build']()
if mode!='prior':
 audit=runpy.run_path(str(root/'build_signal_original_corridor_dusk_sky_water_2004.py'))['build'](mode=='sky-water-v2',2);(R/f'original-corridor-third-{mode}-appearance-private.json').write_text(json.dumps(audit,indent=2))
D=json.load(open(R/'original-corridor-third-refined-deck-private.json'));V=np.asarray(D['vertices']).reshape(-1,31,3);ss=np.linspace(D['stationStart'],D['stationEnd'],len(V))
s.render.resolution_x=768;s.render.resolution_y=512;s.render.resolution_percentage=100;s.render.use_border=s.render.use_crop_to_border=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.shift_x=c.data.shift_y=0;s.cycles.samples=24;s.cycles.adaptive_threshold=.09;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_persistent_data=False
bpy.context.view_layer.update();deps=bpy.context.evaluated_depsgraph_get();checked=[]
for i in (0,len(V)//2):
 p=Vector(V[i,15,:]);h,l,n,ix,obj,m=s.ray_cast(deps,p+Vector((0,0,2.1)),Vector((0,0,-1)),distance=4.2);assert h and obj.name in ('2004 next corridor corridor refined upper promenade paving','2004 third corridor corridor refined upper promenade paving') and abs(l.z-p.z)<.06
 c.location=l+Vector((0,0,1.65));d=Vector(V[min(i+4,len(V)-1),15,:]-V[max(i-4,0),15,:]);d.z=0;d.normalize();assert not s.ray_cast(deps,c.location,d,distance=1.5)[0]
 d.z=-.035;c.rotation_euler=d.to_track_quat('-Z','Y').to_euler();c.data.lens=25
 s.render.filepath=str(R/f'original-corridor-third-{mode}-walk-{i}-actual-private.png');bpy.ops.render.render(write_still=True);checked.append(dict(row=i,station=float(ss[i]),eyeHeightM=1.65,forwardClearanceM=1.5,groundObject=obj.name))
(R/f'original-corridor-third-{mode}-walk-audit-private.json').write_text(json.dumps(checked,indent=2))
cs={q['row']:q for q in json.load(open(R/'original-corridor-third-reserve-cameras-private.json'))};s.render.resolution_x=900;s.render.resolution_y=450
for i in map(int,sys.argv[sys.argv.index('--')+2:]):
 q=cs[i];assert q['part']=='holdout';M=np.asarray(q['cameraFrame']);c.location=Vector(B@np.asarray(q['cameraLocalM']));c.rotation_euler=Matrix(B@M.T@np.diag([1,-1,-1])).to_euler();c.data.lens=36*q['focalPx']/900;s.render.filepath=str(R/f'original-corridor-third-{mode}-{i}-actual-private.png');bpy.ops.render.render(write_still=True)
