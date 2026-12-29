"""Actual fixed source-camera comparisons and human-height translated
walk view for the original-capture physical deck pilot."""
import bpy,numpy as np,json,sys,runpy
from pathlib import Path
from mathutils import Vector,Matrix
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';cs={q['row']:q for q in json.load(open(R/'original-corridor-expanded-reference-cameras-private.json'))};D=json.load(open(R/'original-corridor-deck-context-pilot-private.json'));B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);s=bpy.context.scene;c=s.camera;s.frame_set(85);variant=sys.argv[sys.argv.index('--')+1];assert variant in ('oldpilot','refined','walk')
result=runpy.run_path(str(Path.cwd()/('quality-pilot-387/build_signal_original_corridor_deck_pilot_2004.py' if variant=='oldpilot' else 'quality-pilot-387/build_signal_original_corridor_refined_deck_2004.py')))['build']();print(json.dumps(result),flush=True);
if variant!='oldpilot':(R/'original-corridor-refined-build-audit-private.json').write_text(json.dumps(result,indent=2));D=json.load(open(R/'original-corridor-refined-deck-private.json'))
s.render.resolution_x=900;s.render.resolution_y=450;s.render.resolution_percentage=100;s.render.use_border=s.render.use_crop_to_border=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.shift_x=c.data.shift_y=0;s.cycles.samples=24;s.cycles.adaptive_threshold=.09;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_persistent_data=False
if variant in ('oldpilot','refined'):
 for i in map(int,sys.argv[sys.argv.index('--')+2:]):
  q=cs[i];assert q['part']=='holdout';M=np.array(q['cameraFrame']);c.location=Vector(B@np.array(q['cameraLocalM']));c.rotation_euler=Matrix(B@M.T@np.diag([1,-1,-1])).to_euler();c.data.lens=36*q['focalPx']/900;s.render.filepath=str(R/f'original-corridor-refined-{i}-{variant}-actual-private.png');bpy.ops.render.render(write_still=True)
else:
 # Validate newly added independent corridor before walking proof. This
 # is not an end-to-end navigation claim; ends remain unconnected.
 V=np.asarray(D['vertices']).reshape(-1,31,3);name='2004 original corridor refined upper promenade paving';o=bpy.data.objects[name];bpy.context.view_layer.update();deps=bpy.context.evaluated_depsgraph_get();checked=0;okGround=0;eyeClear=0;topMismatch=[]
 for row in V[::2]:
  # Interior clearance probes, excluding modeled rail/land edge.
  for j in (9,12,15,18,21):
   p=Vector(row[j]);a=p+Vector((0,0,4));hit,l,n,ix,obj,m=s.ray_cast(deps,a,Vector((0,0,-1)),distance=8);checked+=1
   if hit and obj.name==name and abs(l.z-p.z)<.06:
    okGround+=1;eye=l+Vector((0,0,1.65));clear=all(not s.ray_cast(deps,eye,d,distance=.30)[0]for d in (Vector((1,0,0)),Vector((-1,0,0)),Vector((0,1,0)),Vector((0,-1,0))))
    eyeClear+=int(clear)
   elif hit:topMismatch.append(obj.name)
 rec=dict(checked=checked,exactGround=okGround,eyeClear=eyeClear,otherTopObjects=sorted(set(topMismatch)),limits='Actual physical ground and short eye clearance probes along the independent pilot, not complete route traversal.')
 (R/'original-corridor-refined-walk-audit-private.json').write_text(json.dumps(rec,indent=2));print(json.dumps(rec),flush=True)
 q=cs[12];loc=Vector(B@np.array(q['cameraLocalM']));pos=loc+Vector((0,0,3));hit,l,n,ix,obj,m=s.ray_cast(deps,pos,Vector((0,0,-1)),distance=12);assert hit and obj.name==name
 c.location=l+Vector((0,0,1.65));M=np.array(q['cameraFrame']);direction=Vector(B@M[2]);direction.z=-.035;c.rotation_euler=direction.to_track_quat('-Z','Y').to_euler();c.data.lens=25;s.render.resolution_x=768;s.render.resolution_y=512;s.render.filepath=str(R/'original-corridor-refined-walk-actual-private.png');bpy.ops.render.render(write_still=True)
