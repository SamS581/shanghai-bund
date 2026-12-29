"""Actual corrected three-region source-backed deck with separate strict
translated walking and whole-photo reference views. Source sky candidate can
be enabled; previous selected global scenes are not edited."""
import bpy,numpy as np,json,sys,runpy,os
from pathlib import Path
from mathutils import Vector,Matrix
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';root=Path.cwd()/'quality-pilot-387';B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);s=bpy.context.scene;c=s.camera;s.frame_set(85)
mode=sys.argv[sys.argv.index('--')+1];assert mode in ('magnolia','paving','north-quality','water-v3','vendor','east-integrated','vendor-future','vendor-full-context','vendor-future-hull','vendor-north-faces')
for stem in ('refined_deck','landward','proxy_cleanup','next_refined_deck','next_proxy_cleanup','third_refined_deck'):runpy.run_path(str(root/f'build_signal_original_corridor_{stem}_2004.py'))['build']()
if mode!='prior':
 audit=runpy.run_path(str(root/'build_signal_original_corridor_dusk_sky_water_2004.py'))['build'](True,3 if mode in ('water-v3','vendor','east-integrated','vendor-future','vendor-full-context','vendor-future-hull','vendor-north-faces') else 2);(R/f'original-corridor-third-{mode}-appearance-private.json').write_text(json.dumps(audit,indent=2))
if mode in ('magnolia','north-quality','vendor','east-integrated','vendor-future','vendor-full-context','vendor-future-hull','vendor-north-faces'):audit['magnolia']=runpy.run_path(str(root/'build_signal_original_corridor_third_magnolia_surface_2004.py'))['build']()
if mode in ('paving','north-quality'):audit['paving']=runpy.run_path(str(root/'build_signal_original_corridor_third_paving_bands_2004.py'))['build']()
if mode in ('vendor','east-integrated','vendor-future','vendor-full-context','vendor-future-hull','vendor-north-faces'):
 for stem in ('third_landward','third_wall','third_shrub'):audit[stem]=runpy.run_path(str(root/f'build_signal_original_corridor_{stem}_2004.py'))['build']()
 audit['treeProxy']=runpy.run_path(str(root/'build_signal_original_corridor_third_asset_trees_2004.py'))['build'](True,1.15)
 audit['innerCanopy']=runpy.run_path(str(root/'build_signal_original_corridor_third_canopy_hull_2004.py'))['build']()
 audit['innerTexture']=runpy.run_path(str(root/'build_signal_original_corridor_third_canopy_textured_2004.py'))['build'](True,True)
 if mode in ('vendor','vendor-future','vendor-full-context','vendor-future-hull','vendor-north-faces'):audit['vendor']=runpy.run_path(str(root/'build_signal_original_corridor_third_vendor_2004.py'))['build'](True)
 if mode in ('vendor-future','vendor-full-context','vendor-future-hull','vendor-north-faces'):audit['futureCanopy']=runpy.run_path(str(root/'build_signal_original_corridor_future_canopy_2004.py'))['build']()
 if mode=='vendor-north-faces':audit['northMappedFaces']=runpy.run_path(str(root/'build_signal_original_corridor_third_north_visible_face_atlas_2004.py'))['build']()
 if mode in ('vendor-future-hull','vendor-full-context'):audit['futureCanopyHull']=runpy.run_path(str(root/'build_signal_original_corridor_future_canopy_hull_2004.py'))['build']()
 audit['clearance']=runpy.run_path(str(root/'audit_signal_original_corridor_third_integrated_2004.py'))['audit_static']()
 audit['visitors']=runpy.run_path(str(root/'build_signal_original_corridor_third_visitors_2004.py'))['build'](True,True)
 if mode=='vendor-full-context':audit['futureVisitors']=runpy.run_path(str(root/'build_signal_original_corridor_future_anonymous_visitors_2004.py'))['build']()
(R/f'original-corridor-third-{mode}-candidate-audit-private.json').write_text(json.dumps(audit,indent=2))
s.render.resolution_x=768;s.render.resolution_y=512;s.render.resolution_percentage=100;s.render.use_border=s.render.use_crop_to_border=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.shift_x=c.data.shift_y=0;s.cycles.samples=24;s.cycles.adaptive_threshold=.09;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_persistent_data=False
cs={q['row']:q for q in json.load(open(R/'original-corridor-third-reserve-cameras-private.json'))};s.render.resolution_x=900;s.render.resolution_y=450
preview=os.environ.get('BUND_PREVIEW')=='1';denoise=os.environ.get('BUND_DENOISE')=='1';suffix='preview' if preview else ('denoised-actual' if denoise else 'actual')
if preview:s.render.resolution_percentage=50;s.cycles.samples=12;s.cycles.use_denoising=False
elif denoise:raise RuntimeError('This Blender CPU build lacks verified denoiser support; use standard actual render.')
for i in map(int,sys.argv[sys.argv.index('--')+2:]):
 q=cs[i];assert q['part']=='holdout';M=np.asarray(q['cameraFrame']);c.location=Vector(B@np.asarray(q['cameraLocalM']));c.rotation_euler=Matrix(B@M.T@np.diag([1,-1,-1])).to_euler();c.data.lens=36*q['focalPx']/900;s.render.filepath=str(R/f'original-corridor-third-{mode}-{i}-{suffix}-private.png');bpy.ops.render.render(write_still=True)
