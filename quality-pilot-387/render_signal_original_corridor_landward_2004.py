"""Actual west source holdout and 1.65m regional walking-height comparisons."""
import bpy,numpy as np,json,sys,runpy
from pathlib import Path
from mathutils import Vector,Matrix
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';cs={q['row']:q for q in json.load(open(R/'original-corridor-west-reserve-reference-cameras-private.json'))};train={q['row']:q for q in json.load(open(R/'original-corridor-west-reference-cameras-private.json'))};D=json.load(open(R/'original-corridor-refined-deck-private.json'));B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);s=bpy.context.scene;c=s.camera;s.frame_set(85);variant=sys.argv[sys.argv.index('--')+1];assert variant in ('prior','candidate','walk')
base=runpy.run_path(str(Path.cwd()/'quality-pilot-387/build_signal_original_corridor_refined_deck_2004.py'))['build']()
if variant!='prior':
 result=runpy.run_path(str(Path.cwd()/'quality-pilot-387/build_signal_original_corridor_landward_2004.py'))['build']()
 print(json.dumps(result),flush=True);(R/'original-corridor-landward-build-audit-private.json').write_text(json.dumps(result,indent=2))
s.render.resolution_x=900;s.render.resolution_y=450;s.render.resolution_percentage=100;s.render.use_border=s.render.use_crop_to_border=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.shift_x=c.data.shift_y=0;s.cycles.samples=24;s.cycles.adaptive_threshold=.09;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_persistent_data=False
if variant in ('prior','candidate'):
 for i in map(int,sys.argv[sys.argv.index('--')+2:]):
  q=cs[i];assert q['part']=='holdout';M=np.asarray(q['cameraFrame']);c.location=Vector(B@np.asarray(q['cameraLocalM']));c.rotation_euler=Matrix(B@M.T@np.diag([1,-1,-1])).to_euler();c.data.lens=36*q['focalPx']/900;s.render.filepath=str(R/f'original-corridor-landward-{i}-{variant}-actual-private.png');bpy.ops.render.render(write_still=True)
else:
 V=np.asarray(D['vertices']).reshape(-1,31,3);E=np.asarray(json.load(open(R/'original-corridor-landward-extension-private.json'))['vertices']).reshape(-1,31,3);bpy.context.view_layer.update();deps=bpy.context.evaluated_depsgraph_get();checked=0;okGround=0;eyeClear=0;objects=[]
 for vv,which in ((V,'2004 original corridor refined upper promenade paving'),(E,'2004 original regional landward extension paving')):
  for row in vv[::2]:
   for k in (7,12,17,22):
    p=Vector(row[k]);a=p+Vector((0,0,4));hit,l,n,ix,obj,m=s.ray_cast(deps,a,Vector((0,0,-1)),distance=8);checked+=1
    if hit and obj.name==which and abs(l.z-p.z)<.06:
     okGround+=1;eye=l+Vector((0,0,1.65));eyeClear+=int(all(not s.ray_cast(deps,eye,d,distance=.30)[0]for d in (Vector((1,0,0)),Vector((-1,0,0)),Vector((0,1,0)),Vector((0,-1,0)))))
    elif hit:objects.append(obj.name)
 rec=dict(checked=checked,exactGround=okGround,eyeClear=eyeClear,otherTopObjects=sorted(set(objects)),limits='Regional physical probes, not complete route; intentionally modeled benches may occupy some outer-strip ground rays.')
 (R/'original-corridor-landward-walk-audit-private.json').write_text(json.dumps(rec,indent=2));print(json.dumps(rec),flush=True)
 for i in (11,22):
  q=train[i];loc=Vector(B@np.asarray(q['cameraLocalM']));hit,l,n,ix,obj,m=s.ray_cast(deps,loc+Vector((0,0,3)),Vector((0,0,-1)),distance=12);assert hit and obj.name=='2004 original corridor refined upper promenade paving';c.location=l+Vector((0,0,1.65));M=np.asarray(q['cameraFrame']);direction=Vector(B@M[2]);direction.z=-.035;c.rotation_euler=direction.to_track_quat('-Z','Y').to_euler();c.data.lens=25;s.render.resolution_x=768;s.render.resolution_y=512;s.render.filepath=str(R/f'original-corridor-landward-walk-{i}-actual-private.png');bpy.ops.render.render(write_still=True)
