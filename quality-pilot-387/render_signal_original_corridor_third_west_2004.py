"""Actual corrected three-region source-backed deck with separate strict
translated walking and whole-photo reference views. Source sky candidate can
be enabled; previous selected global scenes are not edited."""
import bpy,numpy as np,json,sys,runpy,os
from pathlib import Path
from mathutils import Vector,Matrix
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';root=Path.cwd()/'quality-pilot-387';B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);s=bpy.context.scene;c=s.camera;s.frame_set(85)
mode=sys.argv[sys.argv.index('--')+1];assert mode in ('prior','canopy','landward','combined','hull','textured','kiosk','visitors','asset','hybrid','denseproxy','hybrid-facade','hybrid-dense','hybrid-shrubs','hybrid-mapped','hybrid-seating','hybrid-street','hybrid-seat-toned','hybrid-street-atlas','hybrid-traffic','hybrid-street-combined')
for stem in ('refined_deck','landward','proxy_cleanup','next_refined_deck','next_proxy_cleanup','third_refined_deck'):runpy.run_path(str(root/f'build_signal_original_corridor_{stem}_2004.py'))['build']()
audit=runpy.run_path(str(root/'build_signal_original_corridor_dusk_sky_water_2004.py'))['build'](True,2)
if mode in ('landward','combined','hull','textured','kiosk','visitors','asset','hybrid','denseproxy','hybrid-facade','hybrid-dense','hybrid-shrubs','hybrid-mapped','hybrid-seating','hybrid-street','hybrid-seat-toned','hybrid-street-atlas','hybrid-traffic','hybrid-street-combined'):
 audit['landward']=runpy.run_path(str(root/'build_signal_original_corridor_third_landward_2004.py'))['build']();audit['wall']=runpy.run_path(str(root/'build_signal_original_corridor_third_wall_2004.py'))['build']()
if mode in ('canopy','combined','hull','textured','kiosk','visitors'):
 audit['canopy']=runpy.run_path(str(root/'build_signal_original_corridor_third_canopy_2004.py'))['build']()
 audit['shrub']=runpy.run_path(str(root/'build_signal_original_corridor_third_shrub_2004.py'))['build']()
if mode in ('hull','textured','kiosk','visitors'): audit['hull']=runpy.run_path(str(root/'build_signal_original_corridor_third_canopy_hull_2004.py'))['build']()
if mode in ('textured','kiosk','visitors'): audit['textured']=runpy.run_path(str(root/'build_signal_original_corridor_third_canopy_textured_2004.py'))['build']()
if mode in ('asset','hybrid','denseproxy','hybrid-facade','hybrid-dense','hybrid-shrubs','hybrid-mapped','hybrid-seating','hybrid-street','hybrid-seat-toned','hybrid-street-atlas','hybrid-traffic','hybrid-street-combined'):
 audit['shrub']=runpy.run_path(str(root/'build_signal_original_corridor_third_shrub_2004.py'))['build']()
 audit['treeProxy']=runpy.run_path(str(root/'build_signal_original_corridor_third_asset_trees_2004.py'))['build'](mode in ('denseproxy','hybrid','hybrid-facade','hybrid-dense','hybrid-shrubs','hybrid-mapped','hybrid-seating','hybrid-street','hybrid-seat-toned','hybrid-street-atlas','hybrid-traffic','hybrid-street-combined'),1.15 if mode in ('hybrid','hybrid-facade','hybrid-dense','hybrid-shrubs','hybrid-mapped','hybrid-seating','hybrid-street','hybrid-seat-toned','hybrid-street-atlas','hybrid-traffic','hybrid-street-combined') else 1.0)
 if mode in ('hybrid','hybrid-facade','hybrid-dense','hybrid-shrubs','hybrid-mapped','hybrid-seating','hybrid-street','hybrid-seat-toned','hybrid-street-atlas','hybrid-traffic','hybrid-street-combined'):
  audit['innerCanopy']=runpy.run_path(str(root/'build_signal_original_corridor_third_canopy_hull_2004.py'))['build']();audit['innerTexture']=runpy.run_path(str(root/'build_signal_original_corridor_third_canopy_textured_2004.py'))['build'](True,'source' if mode=='hybrid-dense' else True)
 if mode in ('hybrid-shrubs','hybrid-seating','hybrid-street','hybrid-seat-toned','hybrid-street-atlas','hybrid-traffic','hybrid-street-combined'):audit['shrubVolumes']=runpy.run_path(str(root/'build_signal_original_corridor_third_shrub_volumes_2004.py'))['build']()
 if mode in ('hybrid-seating','hybrid-seat-toned','hybrid-street','hybrid-street-atlas','hybrid-traffic','hybrid-street-combined'):audit['plantingSeat']=runpy.run_path(str(root/'build_signal_original_corridor_third_shrub_seating_2004.py'))['build'](mode=='hybrid-seat-toned')
 if mode=='hybrid-mapped':audit['mappedFaceTexture']=runpy.run_path(str(root/'build_signal_original_corridor_third_west_visible_face_atlas_2004.py'))['build']()
 if mode in ('hybrid-street','hybrid-street-combined','hybrid-traffic'):audit['streetLight']=runpy.run_path(str(root/'build_signal_original_corridor_third_street_lights_2004.py'))['build']()
 if mode in ('hybrid-street-atlas','hybrid-traffic','hybrid-street-combined'):audit['streetAppearance']=runpy.run_path(str(root/'build_signal_original_corridor_third_west_street_marked_appearance_2004.py'))['build']()
 if mode=='hybrid-traffic':audit['streetVehicles']=runpy.run_path(str(root/'build_signal_original_corridor_third_street_vehicles_2004.py'))['build'](True)
 if mode=='hybrid-facade':audit['westFacades']=runpy.run_path(str(root/'build_signal_original_corridor_third_west_facades_2004.py'))['build']()
 audit['kiosk']=runpy.run_path(str(root/'build_signal_original_corridor_third_kiosk_2004.py'))['build'](True)
 audit['clearance']=runpy.run_path(str(root/'audit_signal_original_corridor_third_integrated_2004.py'))['audit_static']()
 if os.environ.get('BUND_CROWD','1')!='0':audit['visitors']=runpy.run_path(str(root/'build_signal_original_corridor_third_visitors_2004.py'))['build'](True)
if mode in ('kiosk','visitors'):
 audit['trunks']=runpy.run_path(str(root/'build_signal_original_corridor_third_trunks_2004.py'))['build']()
 audit['kiosk']=runpy.run_path(str(root/'build_signal_original_corridor_third_kiosk_2004.py'))['build']()
if mode=='visitors':
 audit['clearance']=runpy.run_path(str(root/'audit_signal_original_corridor_third_integrated_2004.py'))['audit_static']()
 audit['northTowerSceneObjectCounts']=runpy.run_path(str(root/'inspect_signal_original_corridor_third_tall_tower_2004.py'))['inspect']()['counts']
 audit['visitors']=runpy.run_path(str(root/'build_signal_original_corridor_third_visitors_2004.py'))['build']()
(R/f'original-corridor-third-west-{mode}-audit-private.json').write_text(json.dumps(audit,indent=2))
s.render.resolution_x=768;s.render.resolution_y=512;s.render.resolution_percentage=100;s.render.use_border=s.render.use_crop_to_border=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.shift_x=c.data.shift_y=0;s.cycles.samples=24;s.cycles.adaptive_threshold=.09;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_persistent_data=False
cs={q['row']:q for q in json.load(open(R/'original-corridor-third-west-reserve-reference-cameras-private.json'))};
if mode in ('kiosk','textured'): cs.update({q['row']:q for q in json.load(open(R/'original-corridor-third-west-kiosk-cameras-private.json')) if q['row'] in (64,69)})
s.render.resolution_x=900;s.render.resolution_y=450
preview=os.environ.get('BUND_PREVIEW')=='1';denoise=os.environ.get('BUND_DENOISE')=='1';suffix='preview' if preview else ('denoised-actual' if denoise else 'actual');suffix=('no-crowd-'+suffix) if os.environ.get('BUND_CROWD','1')=='0' else suffix
if preview:s.render.resolution_percentage=50;s.cycles.samples=12;s.cycles.use_denoising=False
elif denoise:raise RuntimeError('This Blender CPU build lacks verified denoiser support; use standard actual render.')
for i in map(int,sys.argv[sys.argv.index('--')+2:]):
 q=cs[i];assert q['part']=='holdout' or (mode in ('kiosk','textured') and i in (64,69) and q['part']=='train');M=np.asarray(q['cameraFrame']);c.location=Vector(B@np.asarray(q['cameraLocalM']));c.rotation_euler=Matrix(B@M.T@np.diag([1,-1,-1])).to_euler();c.data.lens=36*q['focalPx']/900;s.render.filepath=str(R/f'original-corridor-third-west-{mode}-{i}-{suffix}-private.png');bpy.ops.render.render(write_still=True)
