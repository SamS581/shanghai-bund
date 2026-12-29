"""Independent missing source warm-white river reflection versus the unchanged matched physical base.
Three entire withheld photos, source pose fixed, no crowd, no scene save.
"""
import bpy,numpy as np,json,sys,runpy
from pathlib import Path
from mathutils import Vector,Matrix
root=Path.cwd()/'quality-pilot-387';R=root/'journey-expansion-1493/signal-near-rail-1967';s=bpy.context.scene;c=s.camera
assert 'integrated-static-cache' in bpy.data.filepath
args=sys.argv[sys.argv.index('--')+1:];rows=[int(x)for x in args if ':' not in x] or [72,85];walking=next((x for x in args if ':' in x),None);C={q['row']:q for q in json.load(open(R/'original-corridor-middle-pudong-holdout-cameras-private.json'))};B=np.array([[1,0,0],[0,0,-1],[0,1,0]])
for ob in s.objects:
 if ob.name.startswith('2004 sixth scenic far skyline supported ribbons'):ob.hide_render=True
s.render.resolution_x=880;s.render.resolution_y=560;s.render.resolution_percentage=100;s.render.use_border=s.render.use_crop_to_border=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.shift_x=c.data.shift_y=0;s.cycles.samples=24;s.cycles.adaptive_threshold=.09;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=False;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_persistent_data=False
funcs=runpy.run_path(str(root/'cull_signal_original_corridor_camera_region_2004.py'));audit=[]
for variant in ('warm-white-water',):
 if variant=='warm-white-water':v=runpy.run_path(str(root/'build_signal_original_corridor_middle_white_water_reflection_2004.py'))['build']();print('new middle-route source warm-white reflection',v,flush=True)
 for i in rows:
  q=C[i];assert q['part']=='holdout';M=np.asarray(q['cameraFrame']);c.location=Vector(B@np.asarray(q['cameraLocalM']));c.rotation_euler=Matrix(B@M.T@np.diag([1,-1,-1])).to_euler();c.data.lens=36*q['focalPx']/1100
  hidden,scope=funcs['cull'](c);s.render.filepath=str(R/f'original-corridor-middle-pudong-{i}-{variant}-actual-private.png');print('render static holdout',variant,i,scope,flush=True);bpy.ops.render.render(write_still=True);funcs['restore'](hidden);audit.append(dict(variant=variant,row=i,scope=scope))
(R/'original-corridor-middle-warm-white-water-ab-audit-private.json').write_text(json.dumps(audit,indent=2))

if walking:
 reg,i=walking.split(':');i=int(i);assert reg in ('third','fourth');A=json.loads((R/'original-corridor-middle-pudong-train-cameras-private.json').read_text());anchor=next(x for x in A if x['row']==83);assert anchor['part']=='train';heading=Vector(B@np.asarray(anchor['cameraFrame'])[2]);heading.z=-.055;heading.normalize();runpy.run_path(str(root/'build_signal_original_corridor_middle_tower_faces_2004.py'))['build']();runpy.run_path(str(root/'build_signal_original_corridor_middle_left_pair_solid_2004.py'))['build']();runpy.run_path(str(root/'build_signal_original_corridor_middle_scoped_rail_fixture_2004.py'))['build'](True,False);bpy.context.view_layer.update();D=json.loads((R/f'original-corridor-{reg}-refined-deck-private.json').read_text());V=np.asarray(D['vertices']).reshape(-1,31,3);p=Vector(V[i,15]);dep=bpy.context.evaluated_depsgraph_get();hit,l,n,ix,o,M=s.ray_cast(dep,p+Vector((0,0,2.1)),Vector((0,0,-1)),distance=4.2);assert hit and o.name==f'2004 {reg} corridor corridor refined upper promenade paving' and abs(l.z-p.z)<.06;c.location=l+Vector((0,0,1.65));d=Vector(V[min(i+4,len(V)-1),15]-V[max(i-4,0),15]);d.z=0;d.normalize();c.rotation_euler=heading.to_track_quat('-Z','Y').to_euler();assert not s.ray_cast(dep,c.location,d,distance=1.5)[0] and not s.ray_cast(dep,c.location,-d,distance=1.5)[0];hidden,scope=funcs['cull'](c);s.render.filepath=str(R/f'original-corridor-middle-warm-white-water-walk-{reg}-{i}-actual-private.png');print('warm white actual walking',reg,i,flush=True);bpy.ops.render.render(write_still=True);funcs['restore'](hidden);(R/'original-corridor-middle-warm-white-water-walk-audit-private.json').write_text(json.dumps(dict(region=reg,row=i,eyeHeightM=1.65,groundRayDeviationM=float(abs(l.z-p.z)),clearForwardBackward=True,regionScope=scope,scene='CP1276 optional measured fronts plus CP1280 fixture-only correction; previously translated station B. Water optical layer only new.'),indent=2))
