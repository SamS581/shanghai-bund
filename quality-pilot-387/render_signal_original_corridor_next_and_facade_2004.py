"""Actual next connected regional physical deck or source-fitted west
facade comparison, with existing selected scene preserved. One feature
family per experiment, no untested blanket global replacement."""
import bpy,numpy as np,json,sys,runpy
from pathlib import Path
from mathutils import Vector,Matrix
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);s=bpy.context.scene;c=s.camera;s.frame_set(85);mode=sys.argv[sys.argv.index('--')+1];assert mode in ('next','facade','nextwalk')
root=Path.cwd()/'quality-pilot-387'
M=runpy.run_path(str(root/'build_signal_original_corridor_refined_deck_2004.py'));prior=M['build']()
if mode=='facade':
 result=runpy.run_path(str(root/'build_signal_original_corridor_landward_2004.py'))['build']();f=runpy.run_path(str(root/'build_signal_original_corridor_west_facade_2004.py'))['build']();(R/'original-corridor-west-facade-build-audit-private.json').write_text(json.dumps(f,indent=2));print(json.dumps(f),flush=True);cs={q['row']:q for q in json.load(open(R/'original-corridor-west-reserve-reference-cameras-private.json'))}
else:
 result=runpy.run_path(str(root/'build_signal_original_corridor_next_refined_deck_2004.py'))['build']();(R/'original-corridor-next-build-audit-private.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True);cs={q['row']:q for q in json.load(open(R/'original-corridor-expanded-reference-cameras-private.json'))}
s.render.resolution_x=900;s.render.resolution_y=450;s.render.resolution_percentage=100;s.render.use_border=s.render.use_crop_to_border=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.shift_x=c.data.shift_y=0;s.cycles.samples=24;s.cycles.adaptive_threshold=.09;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_persistent_data=False
if mode in ('next','facade'):
 for i in map(int,sys.argv[sys.argv.index('--')+2:]):
  q=cs[i];assert q['part']=='holdout';M=np.asarray(q['cameraFrame']);c.location=Vector(B@np.asarray(q['cameraLocalM']));c.rotation_euler=Matrix(B@M.T@np.diag([1,-1,-1])).to_euler();c.data.lens=36*q['focalPx']/900;s.render.filepath=str(R/f'original-corridor-{mode}-{i}-candidate-actual-private.png');bpy.ops.render.render(write_still=True)
else:
 D=json.load(open(R/'original-corridor-refined-deck-private.json'));N=json.load(open(R/'original-corridor-next-refined-deck-private.json'));A=np.asarray(D['vertices']).reshape(-1,31,3);V=np.asarray(N['vertices']).reshape(-1,31,3)
 seam=float(np.max(np.linalg.norm(A[-1]-V[0],axis=1)));assert seam<.02,seam
 bpy.context.view_layer.update();deps=bpy.context.evaluated_depsgraph_get();checked=0;okGround=0;eyeClear=0;other=[]
 for vv,which in ((A,'2004 original corridor refined upper promenade paving'),(V,'2004 next corridor corridor refined upper promenade paving')):
  for row in vv[::2]:
   for k in (8,12,16,20,24):
    p=Vector(row[k]);a=p+Vector((0,0,4));hit,l,n,ix,obj,m=s.ray_cast(deps,a,Vector((0,0,-1)),distance=8);checked+=1
    if hit and obj.name==which and abs(l.z-p.z)<.06:
     okGround+=1;eye=l+Vector((0,0,1.65));eyeClear+=int(all(not s.ray_cast(deps,eye,d,distance=.30)[0]for d in (Vector((1,0,0)),Vector((-1,0,0)),Vector((0,1,0)),Vector((0,-1,0)))))
    elif hit:other.append(obj.name)
 rec=dict(checked=checked,exactGround=okGround,eyeClear=eyeClear,maximumSeamM=seam,otherTopObjects=sorted(set(other)),limits='Regional geometry probes; no full 490m route or actual runtime path claimed.')
 (R/'original-corridor-next-walk-audit-private.json').write_text(json.dumps(rec,indent=2));print(json.dumps(rec),flush=True)
 # True physical walking height near seam and later context, facing along route.
 for i in (0,len(V)//2):
  p=V[i,15,:];loc=Vector(p);hit,l,n,ix,obj,m=s.ray_cast(deps,loc+Vector((0,0,4)),Vector((0,0,-1)),distance=10);assert hit;c.location=l+Vector((0,0,1.65));t=Vector(V[min(i+4,len(V)-1),15,:]-V[max(i-4,0),15,:]);t.z=-.035;c.rotation_euler=t.to_track_quat('-Z','Y').to_euler();c.data.lens=25;s.render.resolution_x=768;s.render.resolution_y=512;s.render.filepath=str(R/f'original-corridor-next-walk-{i}-actual-private.png');bpy.ops.render.render(write_still=True)
