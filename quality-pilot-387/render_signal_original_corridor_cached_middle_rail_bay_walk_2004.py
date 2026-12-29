"""Actual walking-height one-bay physical rail/deck geometry candidate frames.
Only previously qualified CP1272 facade fronts and CP1275 grounded pair are
introduced. No provisional sky, ribbon, crowd, or other optional variant.
The independent actual A/B evaluates a fixed viewpoint; a second candidate
view verifies real camera translation on the measured walkable deck.
"""
import bpy,numpy as np,json,sys,runpy
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';root=Path.cwd()/'quality-pilot-387';s=bpy.context.scene;c=s.camera;assert 'integrated-static-cache' in bpy.data.filepath
args=sys.argv[sys.argv.index('--')+1:];assert len(args)==2;stations=[x.split(':') for x in args];A=json.loads((R/'original-corridor-middle-pudong-train-cameras-private.json').read_text());anchor=next(x for x in A if x['row']==83);assert anchor['part']=='train';B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);heading=Vector(B@np.asarray(anchor['cameraFrame'])[2]);heading.z=-.055;heading.normalize()
for ob in s.objects:
 if ob.name.startswith('2004 sixth scenic far skyline supported ribbons'):ob.hide_render=True
s.render.resolution_x=880;s.render.resolution_y=560;s.render.resolution_percentage=100;s.render.use_border=s.render.use_crop_to_border=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.shift_x=c.data.shift_y=0;c.data.lens=36*anchor['focalPx']/1100;s.cycles.samples=24;s.cycles.adaptive_threshold=.09;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=False;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_persistent_data=False
funcs=runpy.run_path(str(root/'cull_signal_original_corridor_camera_region_2004.py'));checks=[];audit={};cameraPositions=[]
def render(reg,i,variant):
 bpy.context.view_layer.update();D=json.loads((R/f'original-corridor-{reg}-refined-deck-private.json').read_text());V=np.asarray(D['vertices']).reshape(-1,31,3);assert 1<=i<len(V)-1;p=Vector(V[i,15]);dep=bpy.context.evaluated_depsgraph_get();hit,l,n,ix,o,M=s.ray_cast(dep,p+Vector((0,0,2.1)),Vector((0,0,-1)),distance=4.2);assert hit and o.name==f'2004 {reg} corridor corridor refined upper promenade paving' and abs(l.z-p.z)<.06;c.location=l+Vector((0,0,1.65));d=Vector(V[min(i+4,len(V)-1),15]-V[max(i-4,0),15]);d.z=0;d.normalize();h=heading.copy();
 if len(cameraPositions)==2:
  bay=V[int(stations[0][1]),0];h=Vector(bay)-c.location;h.z=-.055*h.xy.length;h.normalize()
 c.rotation_euler=h.to_track_quat('-Z','Y').to_euler();assert not s.ray_cast(dep,c.location,d,distance=1.5)[0];assert not s.ray_cast(dep,c.location,-d,distance=1.5)[0];cameraPositions.append(np.array(c.location));scope={};hidden,scope=funcs['cull'](c);s.render.filepath=str(R/f'original-corridor-middle-rail-bay-walk-{reg}-{i}-{variant}-actual-private.png');print('actual walking eye height',reg,i,variant,flush=True);bpy.ops.render.render(write_still=True);funcs['restore'](hidden);checks.append(dict(region=reg,row=i,variant=variant,eyeHeightM=1.65,groundRayDeviationM=float(abs(l.z-p.z)),centerClearForwardBackward=True,scope=scope))
audit['facades']=runpy.run_path(str(root/'build_signal_original_corridor_middle_tower_faces_2004.py'))['build']();audit['pair']=runpy.run_path(str(root/'build_signal_original_corridor_middle_left_pair_solid_2004.py'))['build']();builder=runpy.run_path(str(root/'build_signal_original_corridor_middle_scoped_rail_fixture_2004.py'))['build'];audit['fixtureOnly']=builder(True,False);reg,i=stations[0];render(reg,int(i),'prior');audit['railBay']=runpy.run_path(str(root/'build_signal_original_corridor_middle_rail_bay_correction_2004.py'))['build']();render(reg,int(i),'candidate');reg,i=stations[1];render(reg,int(i),'candidate');assert np.linalg.norm(cameraPositions[0]-cameraPositions[1])<1.e-8;travel=float(np.linalg.norm(cameraPositions[1]-cameraPositions[2]));assert travel>10
(R/'original-corridor-middle-rail-bay-walk-audit-private.json').write_text(json.dumps(dict(walkingViews=checks,actualTranslationM=travel,candidate=audit,limits='Actual walking-height prior and one-bay physical correction; common CP1276 optional skyline, CP1280 fixture cleanup, prior sky/water. No true tracked lights altered. No browser/day-night acceptance yet.'),indent=2))
