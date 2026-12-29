"""Actual third-region continuous physical walking-height scene with
the latest selected/experimental contextual surfaces. Test day/dusk/night
against the existing separate global lighting bases; source third region
is dusk, so alternate lighting is an approximation and not a day/night
photo validation. No edits to selected blend files."""
import bpy,numpy as np,json,sys,runpy,os
from mathutils import Vector
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';root=Path.cwd()/'quality-pilot-387';s=bpy.context.scene;c=s.camera;s.frame_set(85);arg=sys.argv[sys.argv.index('--')+1:];time=arg[0];assert time in ('day','dusk','night');hybrid='hybrid' in arg or 'hybrid-dense' in arg;proxy='asset' in arg or hybrid;withCrowd='crowd' in arg;headingMode=next((x for x in ('east','west','north','south') if x in arg),'west')
def build(stem,*args):return runpy.run_path(str(root/f'build_signal_original_corridor_{stem}_2004.py'))['build'](*args)
audit={}
for stem in ('refined_deck','landward','proxy_cleanup','next_refined_deck','next_proxy_cleanup','third_refined_deck'):build(stem)
if time=='dusk':
 audit['duskSkyRiver']=build('dusk_sky_water',True,3 if 'water-v3' in arg else 2)
 if 'magnolia' in arg:audit['magnoliaPhotographicFace']=build('third_magnolia_surface')
for stem in ('third_landward','third_wall','third_shrub'):audit[stem]=build(stem)
if proxy:
 audit['treesLicensedProxy']=build('third_asset_trees',hybrid,1.15 if hybrid else 1.)
 if hybrid:
  audit['hull']=build('third_canopy_hull');audit['innerTexture']=build('third_canopy_textured',True,'source' if 'hybrid-dense' in arg else True)
else:
 for stem in ('third_canopy','third_canopy_hull','third_canopy_textured','third_trunks'):audit[stem]=build(stem)
if 'shrubs' in arg or 'seating' in arg:audit['shrubVolumes']=build('third_shrub_volumes')
if 'seating' in arg:audit['plantingSeat']=build('third_shrub_seating','seat-toned' in arg)
if 'street' in arg and time!='day':audit['streetLight']=build('third_street_lights')
if 'street-atlas' in arg and time=='dusk':audit['streetAppearance']=build('third_west_street_marked_appearance')
if 'facades' in arg and time=='dusk':audit['westFacades']=build('third_west_facades')
if 'future' in arg or 'future-hull' in arg:audit['futureCanopy']=runpy.run_path(str(root/'build_signal_original_corridor_future_canopy_2004.py'))['build']()
if 'future-hull' in arg:audit['futureCanopyHull']=runpy.run_path(str(root/'build_signal_original_corridor_future_canopy_hull_2004.py'))['build']()
audit['kiosk']=build('third_kiosk',time!='day')
# Source dusk reflectance is not a daylight or night image. Physically
# change material illumination and remove baked ambient compensation outside
# dusk. Alternate light appearances must be judged against real references.
if time!='dusk':
 for m in bpy.data.materials:
  if m.use_nodes and ('inferred matte dense shrub' in m.name or 'source shrub physical leaf' in m.name or 'future porous physically shaded foliage' in m.name):
   for n in m.node_tree.nodes:
    if n.type=='BSDF_PRINCIPLED':n.inputs['Emission Strength'].default_value=0.
 for m in bpy.data.materials:
  if not m.use_nodes or not m.name.startswith('2004 third canopy projected tile'):continue
  for n in m.node_tree.nodes:
   if n.type=='BSDF_PRINCIPLED':n.inputs['Emission Strength'].default_value=0.
   if n.type=='VECT_MATH' and n.operation=='SCALE':n.inputs['Scale'].default_value=2.4 if time=='day' else 1.6
audit['staticClearance']=runpy.run_path(str(root/'audit_signal_original_corridor_third_integrated_2004.py'))['audit_static']()
if 'vendor' in arg:
 audit['vendor']=build('third_vendor',time!='day');audit['vendorClearance']=runpy.run_path(str(root/'audit_signal_original_corridor_third_integrated_2004.py'))['audit_static']()
if withCrowd:audit['visitors']=build('third_visitors',True,'natural' in arg)
if 'future-crowd' in arg:audit['futureVisitors']=runpy.run_path(str(root/'build_signal_original_corridor_future_anonymous_visitors_2004.py'))['build']()
D=json.load(open(R/'original-corridor-third-refined-deck-private.json'));V=np.array(D['vertices']).reshape(-1,31,3)
s.render.resolution_x=768;s.render.resolution_y=512;s.render.resolution_percentage=100;s.render.use_border=s.render.use_crop_to_border=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.shift_x=c.data.shift_y=0;s.cycles.samples=int(os.environ.get('BUND_SAMPLES','24'));assert 12<=s.cycles.samples<=96;s.cycles.adaptive_threshold=.09;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_persistent_data=False;c.data.lens=24.
bpy.context.view_layer.update();dep=bpy.context.evaluated_depsgraph_get()
rows=[int(i)for i in arg[1:] if i.isdigit()] or [70,140];checks=[]
preview=os.environ.get('BUND_PREVIEW')=='1';denoise=os.environ.get('BUND_DENOISE')=='1';suffix='preview' if preview else ('denoised-actual' if denoise else 'actual')
if not preview:s.render.resolution_percentage=int(os.environ.get('BUND_RES_PERCENT','100'));assert 60<=s.render.resolution_percentage<=150
if preview:s.render.resolution_percentage=50;s.cycles.samples=12;s.cycles.use_denoising=False
elif denoise:raise RuntimeError('This Blender CPU build lacks verified denoiser support; use standard actual render.')
for i in rows:
 p=Vector(V[i,15]);ok,l,n,ix,obj,M=s.ray_cast(dep,p+Vector((0,0,2.1)),Vector((0,0,-1)),distance=4.2);assert ok and 'third corridor corridor refined upper promenade paving'==obj.name.removeprefix('2004 ') and abs(l.z-p.z)<.06;c.location=l+Vector((0,0,1.65))
 d=Vector(V[min(i+4,len(V)-1),15]-V[max(i-4,0),15]);d.z=0;d.normalize();assert not s.ray_cast(dep,c.location,d,distance=1.5)[0]
 west=Vector(V[i,-1]-V[i,15]);west.z=0;west.normalize();heading=((d*(1 if headingMode=='north' else -1)+west*.10) if headingMode in ('north','south') else (d*.48+west*(1 if headingMode=='west' else -1))).normalized();heading.z=-.055;c.rotation_euler=heading.to_track_quat('-Z','Y').to_euler();s.render.filepath=str(R/f'original-corridor-third-integrated-{time}-{headingMode}-{i}-{suffix}-private.png');bpy.ops.render.render(write_still=True);checks.append(dict(row=i,eyeHeightM=1.65,forwardClearM=1.5))
audit['walkingViews']=checks;(R/f'original-corridor-third-integrated-{time}-{headingMode}-audit-private.json').write_text(json.dumps(audit,indent=2))
