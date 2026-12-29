"""Actual regional walking-height day/dusk/night scenic test using existing
time-specific physical base scenes. New fixture light state follows time;
no claim that dusk-derived source textures are measured daylight/night
reflectance. No scene save or global replacement."""
import bpy,numpy as np,json,sys,runpy
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';root=Path.cwd()/'quality-pilot-387';mode=sys.argv[sys.argv.index('--')+1];assert mode in ('day','dusk','night')
s=bpy.context.scene;c=s.camera;s.frame_set(85)
a=runpy.run_path(str(root/'build_signal_original_corridor_refined_deck_2004.py'))['build']()
b=runpy.run_path(str(root/'build_signal_original_corridor_landward_2004.py'))['build']()
# Use real geometry shared across time modes, explicitly inferred exposure.
for m in bpy.data.materials:
 if m.name.startswith('2004 original warm lantern frosted diffuser'):
  p=m.node_tree.nodes.get('Principled BSDF')
  if mode=='day':p.inputs['Emission Strength'].default_value=0.;p.inputs['Base Color'].default_value=(.54,.56,.52,1.)
  elif mode=='night':p.inputs['Emission Strength'].default_value=3.0
for l in bpy.data.lights:
 if l.name.startswith('2004 original tracked dusk lantern'):
  if mode=='day':l.energy=0
  elif mode=='night':l.energy=46
s.render.resolution_x=768;s.render.resolution_y=512;s.render.resolution_percentage=100;s.render.use_border=s.render.use_crop_to_border=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.shift_x=c.data.shift_y=0;s.cycles.samples=32 if mode=='night' else 24;s.cycles.adaptive_threshold=.09;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_persistent_data=False
D=json.load(open(R/'original-corridor-refined-deck-private.json'));V=np.asarray(D['vertices']).reshape(-1,31,3);ss=np.linspace(D['stationStart'],D['stationEnd'],len(V));bpy.context.view_layer.update();deps=bpy.context.evaluated_depsgraph_get();records=[]
for st in (39.,75.):
 i=int(np.argmin(abs(ss-st)));p=Vector(V[i,15,:]);hit,l,n,ix,obj,m=s.ray_cast(deps,p+Vector((0,0,4)),Vector((0,0,-1)),distance=10);assert hit and obj.name=='2004 original corridor refined upper promenade paving'
 c.location=l+Vector((0,0,1.65));forward=Vector(V[min(i+4,len(V)-1),15,:]-V[max(i-4,0),15,:]);forward.z=-.035;c.rotation_euler=forward.to_track_quat('-Z','Y').to_euler();c.data.lens=25
 s.render.filepath=str(R/f'original-corridor-{mode}-regional-walk-{int(st)}-actual-private.png');bpy.ops.render.render(write_still=True);records.append(dict(station=st,eyeHeightM=1.65,groundObject=obj.name))
(R/f'original-corridor-{mode}-regional-walk-audit-private.json').write_text(json.dumps(dict(mode=mode,records=records,limits='Actual physical translated views; source dusk textures are approximate material reused under existing day/night scene illumination. No exact time-specific source comparisons claimed.'),indent=2))
