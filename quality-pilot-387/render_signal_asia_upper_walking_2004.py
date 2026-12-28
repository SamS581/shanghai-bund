"""Actual perspective render from approximate calibrated reference location.
No photos used as background. Distortion comparison is an independent postwarp."""
import bpy,numpy as np,json,sys,runpy
from pathlib import Path
from mathutils import Matrix,Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';i=int(sys.argv[-2]);tag=sys.argv[-1];eye=tag.endswith('-eye');variant=tag.removesuffix('-eye');D=json.load(open(R/('night-reference-west-eye-pose-private.json' if eye else 'night-reference-west-pose-private.json'))) if i==16 else json.load(open(R/('night-reference-perspective-eye-calibrations-private.json' if eye else 'night-reference-perspective-calibrations-private.json')))[str(i)];s=bpy.context.scene;c=s.camera;c.location=Vector(D['position']);Q=np.array(D['frame']);c.rotation_euler=Matrix(Q@np.diag([1,1,-1])).to_euler();c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.lens=36*D['parameters'][3]/1008;c.data.shift_x=c.data.shift_y=0
s.cycles.samples=32;s.cycles.adaptive_threshold=.10;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True
s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_persistent_data=False;s.render.resolution_x=756;s.render.resolution_y=567;s.render.resolution_percentage=100;s.render.use_border=s.render.use_crop_to_border=False
if variant in ('source-atlas','source-atlas-strong','source-atlas-ambient','source-sphere','source-sphere-balanced','source-sphere-heritage','source-sphere-irradiance','source-sphere-irradiance-strong'):
 print(json.dumps(runpy.run_path(str(Path.cwd()/'quality-pilot-387/build_signal_night_illuminated_facade_atlas_2004.py'))['build']()),flush=True)
if variant in ('source-atlas','source-atlas-strong','source-atlas-ambient','source-sphere','source-sphere-balanced','source-sphere-heritage','source-sphere-irradiance','source-sphere-irradiance-strong'):
 print(json.dumps(runpy.run_path(str(Path.cwd()/'quality-pilot-387/build_signal_pearl_night_palette_2004.py'))['build'](strong=variant!='source-atlas')),flush=True)
if variant in ('source-sphere','source-sphere-balanced','source-sphere-heritage','source-sphere-irradiance','source-sphere-irradiance-strong'):
 print(json.dumps(runpy.run_path(str(Path.cwd()/'quality-pilot-387/build_signal_pearl_night_spherical_texture_2004.py'))['build']()),flush=True)
if variant in ('source-atlas-ambient','source-sphere-balanced','source-sphere-heritage','source-sphere-irradiance','source-sphere-irradiance-strong'):
 print(json.dumps(runpy.run_path(str(Path.cwd()/'quality-pilot-387/build_signal_night_bounded_ambient_balance_2004.py'))['build'](diffuse_scale=2.8 if variant in ('source-sphere-balanced','source-sphere-heritage','source-sphere-irradiance','source-sphere-irradiance-strong') else 1.65)),flush=True)
if variant=='source-sphere-heritage':
 print(json.dumps(runpy.run_path(str(Path.cwd()/'quality-pilot-387/build_signal_night_heritage_washes_2004.py'))['build']()),flush=True)
if variant in ('source-sphere-irradiance','source-sphere-irradiance-strong'):
 print(json.dumps(runpy.run_path(str(Path.cwd()/'quality-pilot-387/build_signal_night_heritage_irradiance_2004.py'))['build'](strength=4.5 if variant=='source-sphere-irradiance-strong' else 1.6)),flush=True)
if variant in ('asia-source','asia-registered'):
 print(json.dumps(runpy.run_path(str(Path.cwd()/'quality-pilot-387/build_signal_asia_night_upper_source_2004.py'))['build'](registered=variant=='asia-registered')),flush=True)
s.render.filepath=str(R/f'night-reference-{i:02}-{tag}-actual-private.png');bpy.ops.render.render(write_still=True)
