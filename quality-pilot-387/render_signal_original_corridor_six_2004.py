"""Actual complete six-region physical scene candidate and baseline in the same
source-camera frame or true walking eye height. Previous global scenes are
not edited; dusk original source only, alternate lighting is approximation."""
import bpy,numpy as np,json,sys,runpy,os
from pathlib import Path
from mathutils import Vector,Matrix
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';root=Path.cwd()/'quality-pilot-387';s=bpy.context.scene;c=s.camera;s.frame_set(85);args=sys.argv[sys.argv.index('--')+1:];time=args[0];mode=args[1];region=next((x for x in ('fourth','fifth','sixth') if x in args[2:]),'fifth');assert time in ('day','dusk','night') and mode in ('baseline','full','walk','walk-crowd','audit','tour','diagnose','east-holdout','reflection-ab')
def build(stem,*arg):
 print('building',stem,arg,flush=True);result=runpy.run_path(str(root/f'build_signal_original_corridor_{stem}_2004.py'))['build'](*arg);print('built',stem,flush=True);return result
audit={}
for stem in ('refined_deck','landward','proxy_cleanup','next_refined_deck','next_proxy_cleanup','third_refined_deck'):build(stem)
if time=='dusk':audit['duskAppearance']=build('dusk_sky_water',True,3);audit['magnolia']=build('third_magnolia_surface')
if time=='dusk' and 'reflection' in args:audit['sourceWaterReflection']=build('sixth_water_reflections')
if time=='dusk' and 'far-skyline' in args:audit['farSkyline']=build('sixth_far_skyline',True,True)
if time!='dusk' and 'far-context-alt' in args:audit['farContextAlternate']=build('sixth_far_context_alt',time)
if time=='dusk' and 'forward-anchor' in args:audit['forwardSkyline']=build('sixth_forward_skyline_anchor',0.)
if time=='dusk' and 'pudong-anchor' in args:audit['pudongSkyline']=build('sixth_pudong_skyline_selected')
if time=='day' and 'pudong-anchor-day' in args:audit['pudongSkylineDay']=build('sixth_pudong_skyline_day_alt')
if time!='dusk' and 'forward-anchor-alt' in args:audit['forwardSkylineAlternate']=build('sixth_forward_skyline_alt',time)
if time=='dusk' and 'right-relief' in args:audit['rightRelief']=build('sixth_right_skyline_relief',0.)
for stem in ('third_landward','third_wall','third_shrub','third_shrub_volumes','third_shrub_seating'):audit[stem]=build(stem)
audit['thirdTree']=build('third_asset_trees',True,1.15);audit['thirdHull']=build('third_canopy_hull');audit['thirdSourceCanopy']=build('third_canopy_textured',True,True)
audit['futureTrees']=runpy.run_path(str(root/'build_signal_original_corridor_future_canopy_2004.py'))['build']()
if 'hull' in args:audit['futureHull']=runpy.run_path(str(root/'build_signal_original_corridor_future_canopy_hull_2004.py'))['build']()
audit['fourth']=build('fourth_refined_deck')
if 'native' in args:audit['nativeFourth']=build('native_deck_tiles','fourth')
if mode!='baseline':
 for reg in ('fifth','sixth'):
  audit[reg]=build('remaining_refined_deck',reg)
  if 'native' in args:audit['native'+reg.title()]=build('native_deck_tiles',reg)
 if 'intrinsic' in args:audit['intrinsicStone']=build('native_stone_intrinsic')
 if 'low-vegetation' in args:audit['lowVegetation']=build('remaining_low_vegetation')
 if 'vendor' in args:audit['remainingVendors']=build('remaining_vendors',time!='day')
 if 'vendor-display' in args:audit['vendorDisplays']=build('vendor_display',time)
 if 'forward-cleanup' in args:audit['forwardProxyCleanup']=build('forward_proxy_cleanup')
 if 'forward-complete' in args:assert 'forward-cleanup' not in args;audit['forwardProxyCleanupComplete']=build('forward_proxy_cleanup_complete')
 if 'forward-canopy' in args:assert 'forward-cleanup' in args or 'forward-complete' in args;audit['forwardCanopy']=build('future_canopy_hull')
 if 'endpoint-context' in args:audit['endpointContext']=build('endpoint_context',time)
 if 'forward-sky-cleanup' in args:assert time=='dusk' and 'forward-complete' in args;audit['forwardSkyConflictCleanup']=build('forward_sky_conflict_cleanup')
 if 'forward-sky-cleanup-alt' in args:assert time!='dusk' and 'forward-complete' in args;audit['forwardSkyCleanupAlternate']=build('forward_sky_cleanup_alt',time)
 if 'canopy-leaves' in args:assert 'forward-canopy' in args;audit['canopyLeafDetail']=build('sixth_canopy_leaf_surface')
 if 'hedge-band' in args:audit['hedgeBand']=build('sixth_hedge_band')
 if 'trim-unused' in args:
  removed=0
  for reg in ('fourth','fifth','sixth'):
   ob=bpy.data.objects.get(f'2004 {reg} corridor corridor refined upper promenade paving');assert ob
   mesh=ob.data;old=[mesh.materials[p.material_index].name for p in mesh.polygons];used={p.material_index for p in mesh.polygons}
   for idx in reversed(range(len(mesh.materials))):
    if idx not in used:mesh.materials.pop(index=idx);removed+=1
   assert old==[mesh.materials[p.material_index].name for p in mesh.polygons]
  audit['unusedTileMaterialSlotsRemoved']=removed
  audit['orphanDatablocksPurged']=bpy.data.orphans_purge(do_recursive=True)
 if 'cache-static' in args:
  assert time=='dusk' and all(v in args for v in ('native','reflection','far-skyline','intrinsic','vendor','low-vegetation'))
  # Save a fresh local assembled static scene, not global selected file.
  # Reusable for subsequent geographic crowd bands without rebuilding geometry.
  cache=R/'original-corridor-six-region-dusk-integrated-static-cache-private.blend';assert not cache.exists();(R/'original-corridor-six-region-dusk-integrated-static-cache-audit-private.json').write_text(json.dumps(audit,indent=2));bpy.ops.wm.save_as_mainfile(filepath=str(cache),compress=True)
 crowd=next((float(q.split('=')[1])for q in args if q.startswith('crowd-center=')),None)
 if crowd is not None:
  width=next((float(q.split('=')[1])for q in args if q.startswith('crowd-width=')),65.)
  scanned='scan-crowd' in args;assert not ('scan-extended' in args and not scanned)
  if 'scan-extended' in args:os.environ['BUND_SCAN_EXTENDED']='1'
  if 'scan-full-route' in args:assert scanned;os.environ['BUND_SCAN_FULL_ROUTE']='1'
  audit['remainingCrowd']=build('remaining_cc0_crowd',crowd,width,scanned)
  if 'endpoint-crowd' in args:assert 'endpoint-context' in args;audit['endpointCrowd']=build('endpoint_crowd')
 if 'pier-pbr' in args:audit['pierPBR']=build('pier_pbr')
 if 'skip-global-audit' not in args:
  bounds=(3,6) if 'new-audit' in args else ((0,3) if 'old-audit' in args else (0,6));audit['clearance']=runpy.run_path(str(root/'audit_signal_original_corridor_six_integrated_2004.py'))['audit_static'](*bounds)
 else:audit['clearance']={'limits':'Full static audit skipped in this render-only invocation; each eye-height view tests exact deck hit and unobstructed forward ray.'}
 if mode=='audit':
  (R/'original-corridor-six-integrated-audit-private.json').write_text(json.dumps(audit,indent=2));sys.exit(0)
if mode=='walk-crowd':
 audit['thirdCrowd']=build('third_visitors',True,True)
 audit['futureCrowd']=runpy.run_path(str(root/'build_signal_original_corridor_future_anonymous_visitors_2004.py'))['build']()
 if 'vendor' in args:audit['vendor']=build('third_vendor',time!='day')
if time in ('day','night'):
 # Temporary physical fixtures are constructed with dusk parameters. Do not
 # display illuminated lamps in daylight; night uses bounded warmer estimates,
 # not independent radiometry.
 alt={'physicalLamplightMode':time,'lightCount':0,'glassMaterials':0}
 for ld in bpy.data.lights:
  if ld.name.startswith('2004 ') and any(k in ld.name.lower() for k in ('tracked dusk lantern','warm lantern')):
   ld.energy=0. if time=='day' else min(48.,max(32.,ld.energy*1.35));alt['lightCount']+=1
 for m in bpy.data.materials:
  if m.use_nodes and m.name.startswith('2004 ') and ('warm lantern' in m.name.lower() or 'frosted diffuser' in m.name.lower()):
   for n in m.node_tree.nodes:
    if n.type=='BSDF_PRINCIPLED':n.inputs['Emission Strength'].default_value=0. if time=='day' else 3.2;alt['glassMaterials']+=1
 audit['alternateFixtureLighting']=alt
 if time=='night' and 'night-fill' in args:audit['nightFill']=build('remaining_night_fill')
 if time=='night' and 'night-fill-strong' in args:assert 'night-fill' not in args;audit['nightFillStrong']=build('remaining_night_fill',6.5,650.)
 if time=='night' and 'night-heritage' in args:audit['nightHeritageWash']=build('night_heritage_wash',.60)
 if time=='night' and 'night-fill-balanced' in args:assert 'night-fill' not in args and 'night-fill-strong' not in args;audit['nightFillBalanced']=build('remaining_night_fill',6.,520.,'night-fill-local' in args)
 if time=='night' and 'night-heritage-balanced' in args:assert 'night-heritage' not in args;audit['nightHeritageWashBalanced']=build('night_heritage_wash',.32,True)
if time!='dusk':
 for m in bpy.data.materials:
  if m.use_nodes and any(k in m.name for k in ('third canopy projected tile','inferred matte dense shrub','future porous physically shaded foliage')):
   for n in m.node_tree.nodes:
    if n.type=='BSDF_PRINCIPLED':n.inputs['Emission Strength'].default_value=0.
s.render.resolution_x=900;s.render.resolution_y=450;s.render.resolution_percentage=100;s.render.use_border=s.render.use_crop_to_border=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.shift_x=c.data.shift_y=0;s.cycles.samples=24;s.cycles.adaptive_threshold=.09;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree='no-light-tree' not in args;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_persistent_data=False
if time=='night' and 'night-heritage-continuous' in args:audit['nightHeritageContinuous']=build('night_heritage_continuous')
if time=='day' and 'clear-day' in args:audit['clearDay']=build('clear_day',2.2,.55,2) if 'clear-day-v2' in args else build('clear_day')
if time=='day' and 'clear-day-water' in args:assert 'clear-day' in args;audit['clearDayWater']=build('clear_day_water')
if time=='night' and 'night-early-haze-fill' in args:audit['nightEarlyHazeFill']=build('night_sky_and_early_fill')
preview=os.environ.get('BUND_PREVIEW')=='1';suffix=('forward-sky-cleanup-alt-' if 'forward-sky-cleanup-alt' in args else '')+('forward-sky-cleanup-' if 'forward-sky-cleanup' in args else '')+('canopy-leaves-' if 'canopy-leaves' in args else '')+('hedge-band-' if 'hedge-band' in args else '')+('forward-complete-' if 'forward-complete' in args else '')+('endpoint-context-' if 'endpoint-context' in args else '')+('forward-cleanup-' if 'forward-cleanup' in args else '')+('forward-canopy-' if 'forward-canopy' in args else '')+('vendor-display-' if 'vendor-display' in args else '')+('region-cull-' if 'region-cull' in args else '')+('right-relief-' if 'right-relief' in args else '')+('low-vegetation-' if 'low-vegetation' in args else '')+('crowd-' if any(q.startswith('crowd-center=')for q in args)else '')+('scan-crowd-' if 'scan-crowd' in args else '')+('scan-extended-' if 'scan-extended' in args else '')+('scan-full-route-' if 'scan-full-route' in args else '')+('endpoint-crowd-' if 'endpoint-crowd' in args else '')+('pier-pbr-' if 'pier-pbr' in args else '')+('clear-day-' if 'clear-day' in args else '')+('clear-day-v2-' if 'clear-day-v2' in args else '')+('clear-day-water-' if 'clear-day-water' in args else '')+('intrinsic-' if 'intrinsic' in args else '')+('pudong-anchor-day-' if 'pudong-anchor-day' in args else '')+('pudong-anchor-' if 'pudong-anchor' in args else '')+('forward-anchor-alt-' if 'forward-anchor-alt' in args else '')+('forward-anchor-' if 'forward-anchor' in args else '')+('night-fill-balanced-' if 'night-fill-balanced' in args else '')+('night-fill-local-' if 'night-fill-local' in args else '')+('night-early-haze-fill-' if 'night-early-haze-fill' in args else '')+('night-heritage-balanced-' if 'night-heritage-balanced' in args else '')+('night-heritage-continuous-' if 'night-heritage-continuous' in args else '')+('night-fill-strong-' if 'night-fill-strong' in args else '')+('night-heritage-' if 'night-heritage' in args else '')+('night-fill-' if 'night-fill' in args else '')+('far-context-alt-' if 'far-context-alt' in args else '')+('far-skyline-' if 'far-skyline' in args else '')+('reflection-' if 'reflection' in args else '')+('vendor-' if 'vendor' in args else '')+('native-' if 'native' in args else '')+('preview' if preview else 'actual')
# Bound artifact basename length while retaining an exact variant fingerprint.
# Full configuration lives in the sidecar, preventing long flag combinations
# from failing on filesystems with a 255-byte component limit.
import hashlib
fullSuffix=suffix
if len(suffix)>150 or 'scan-crowd' in args:
 suffix=suffix[:65].rstrip('-')+'-cfg-'+hashlib.sha256(json.dumps(args,separators=(',',':')).encode()).hexdigest()[:16]+'-'+('preview' if preview else 'actual')
audit['renderConfiguration']=dict(arguments=args,fullVariant=fullSuffix,artifactVariant=suffix)
if preview:s.render.resolution_percentage=50;s.cycles.samples=12
(R/f'original-corridor-six-{time}-{mode}-{suffix}-pre-render-audit-private.json').write_text(json.dumps(audit,indent=2))
if mode=='diagnose':
 # Source-grounded ray inspection of visible geometry in the actual walking
 # camera, not an image-space visual guess. Sample the water/skyline/ground.
 reg='sixth';i=80;D=json.load(open(R/('original-corridor-refined-deck-private.json' if reg=='first' else 'original-corridor-next-refined-deck-private.json' if reg=='second' else f'original-corridor-{reg}-refined-deck-private.json')));V=np.asarray(D['vertices']).reshape(-1,31,3);p=Vector(V[i,15]);dep=bpy.context.evaluated_depsgraph_get();hit,l,n,ix,o,M=s.ray_cast(dep,p+Vector((0,0,2.1)),Vector((0,0,-1)),distance=4.2);expected=('2004 original corridor refined upper promenade paving' if reg=='first' else '2004 next corridor corridor refined upper promenade paving' if reg=='second' else f'2004 {reg} corridor corridor refined upper promenade paving');assert hit and o.name==expected
 c.location=l+Vector((0,0,1.65));d=Vector(V[i+4,15]-V[i-4,15]);d.z=0;d.normalize();w=Vector(V[i,-1]-V[i,15]);w.z=0;w.normalize();d0=.48*d-w;d0.z=-.055;c.rotation_euler=d0.to_track_quat('-Z','Y').to_euler();bpy.context.view_layer.update();dep=bpy.context.evaluated_depsgraph_get()
 rays=[]
 for x,y in [(96,230),(200,230),(300,230),(400,230),(500,235),(600,240),(700,250),(400,245),(470,260),(750,230),(650,80),(650,110),(640,135),(690,88),(700,120),(560,140),(460,85),(560,210),(384,10),(384,400),(100,460)]:
  dr=c.rotation_euler.to_matrix()@Vector(((x-384)/512,-(y-256)/512,-1));dr.normalize();h,l,n,ix,ob,M=s.ray_cast(dep,c.location,dr,distance=3000);rec=dict(px=[x,y],hit=bool(h))
  if h:
   ev=ob.evaluated_get(dep);mat=ev.data.polygons[ix].material_index if ev.type=='MESH' and ix<len(ev.data.polygons) else -1;rec.update(object=ob.name,distanceM=(l-c.location).length,world=list(l),faceIndex=ix,material=ev.data.materials[mat].name if 0<=mat<len(ev.data.materials) and ev.data.materials[mat]else None)
  rays.append(rec)
 (R/'original-corridor-sixth-east-visible-surface-audit-private.json').write_text(json.dumps(rays,indent=2));print([{k:v for k,v in q.items()if k not in ('world','faceIndex')}for q in rays],flush=True)
 sys.exit(0)
elif mode=='tour':
 # Reuse the same assembled scene for multiple true walking-height views.
 s.render.resolution_x=768;s.render.resolution_y=512;c.data.lens=24.;checks=[];bpy.context.view_layer.update();dep=bpy.context.evaluated_depsgraph_get()
 frames=[v.split(':') for v in args[2:] if ':' in v] or [['fourth','95','north'],['fifth','135','north'],['sixth','80','east']]
 for reg,row,heading in frames:
  assert reg in ('first','second','third','fourth','fifth','sixth') and heading in ('north','south','east','west');i=int(row)
  D=json.load(open(R/('original-corridor-refined-deck-private.json' if reg=='first' else 'original-corridor-next-refined-deck-private.json' if reg=='second' else f'original-corridor-{reg}-refined-deck-private.json')));V=np.asarray(D['vertices']).reshape(-1,31,3);assert 0<=i<len(V)
  p=Vector(V[i,15]);hit,l,n,ix,o,M=s.ray_cast(dep,p+Vector((0,0,2.1)),Vector((0,0,-1)),distance=4.2);expected=('2004 original corridor refined upper promenade paving' if reg=='first' else '2004 next corridor corridor refined upper promenade paving' if reg=='second' else f'2004 {reg} corridor corridor refined upper promenade paving');assert hit and o.name==expected and abs(l.z-p.z)<.06
  c.location=l+Vector((0,0,1.65));d=Vector(V[min(i+4,len(V)-1),15]-V[max(i-4,0),15]);d.z=0;d.normalize();w=Vector(V[i,-1]-V[i,15]);w.z=0;w.normalize();d0=(d if heading=='north' else -d if heading=='south' else .48*d+w*(1 if heading=='west' else -1));d0.z=-.055;c.rotation_euler=d0.to_track_quat('-Z','Y').to_euler()
  clear=s.ray_cast(dep,c.location,d0.normalized(),distance=1.5);assert not clear[0],(reg,i,clear[4].name if clear[0]else '')
  scope={}
  if 'region-cull' in args:
   funcs=runpy.run_path(str(root/'cull_signal_original_corridor_camera_region_2004.py'));hidden,scope=funcs['cull'](c);print('render region scope',scope,flush=True)
  s.render.filepath=str(R/f'original-corridor-{reg}-{time}-tour-{heading}-{i}-{suffix}-private.png');print('render true walking view',reg,i,heading,flush=True);bpy.ops.render.render(write_still=True);checks.append(dict(region=reg,row=i,eyeHeightM=1.65,heading=heading,forwardClear=True,regionScope=scope))
  if scope:funcs['restore'](hidden)
 audit['walkingViews']=checks
elif mode=='reflection-ab':
 assert time=='dusk' and 'reflection' not in args
 B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);C={q['row']:q for q in json.load(open(R/'original-corridor-sixth-east-holdout-cameras-private.json'))};rows=[int(q)for q in args[2:]if q.isdigit()] or [158,164]
 for trial in ('prior','reflection'):
  if trial=='reflection':audit['sourceWaterReflection']=build('sixth_water_reflections')
  for i in rows:
   q=C[i];assert q['part']=='holdout';M=np.asarray(q['cameraFrame']);c.location=Vector(B@np.asarray(q['cameraLocalM']));c.rotation_euler=Matrix(B@M.T@np.diag([1,-1,-1])).to_euler();c.data.lens=36*q['focalPx']/900;s.render.filepath=str(R/f'original-corridor-sixth-east-{time}-holdout-{i}-{trial}-{suffix}-private.png');print('render same-scene east A/B',trial,i,flush=True);bpy.ops.render.render(write_still=True)
elif mode=='east-holdout':
 B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);C={q['row']:q for q in json.load(open(R/'original-corridor-sixth-east-holdout-cameras-private.json'))};rows=[int(q)for q in args[2:]if q.isdigit()] or [158,164]
 for i in rows:
  q=C[i];assert q['part']=='holdout';M=np.asarray(q['cameraFrame']);c.location=Vector(B@np.asarray(q['cameraLocalM']));c.rotation_euler=Matrix(B@M.T@np.diag([1,-1,-1])).to_euler();c.data.lens=36*q['focalPx']/900;s.render.filepath=str(R/f'original-corridor-sixth-east-{time}-holdout-{i}-{suffix}-private.png');print('render true east source holdout',i,flush=True);bpy.ops.render.render(write_still=True)
elif mode in ('baseline','full'):
 B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);C={q['row']:q for q in json.load(open(R/f'original-corridor-{region}-reserve-cameras-private.json'))}
 rows=[int(q)for q in args[2:]if q.isdigit()] or list(C)[:2]
 for i in rows:
  q=C[i];assert q['part']=='holdout';M=np.asarray(q['cameraFrame']);c.location=Vector(B@np.asarray(q['cameraLocalM']));c.rotation_euler=Matrix(B@M.T@np.diag([1,-1,-1])).to_euler();c.data.lens=36*q['focalPx']/900;s.render.filepath=str(R/f'original-corridor-{region}-{time}-{mode}-{i}-{suffix}-private.png');bpy.ops.render.render(write_still=True)
else:
 D=json.load(open(R/f'original-corridor-{region}-refined-deck-private.json'));V=np.asarray(D['vertices']).reshape(-1,31,3);s.render.resolution_x=768;s.render.resolution_y=512;c.data.lens=24.;rows=[int(q)for q in args[2:]if q.isdigit()] or [70,140];heading=next((x for x in ('east','west','north','south')if x in args),'north');bpy.context.view_layer.update();dep=bpy.context.evaluated_depsgraph_get();checks=[]
 for i in rows:
  p=Vector(V[i,15]);hit,l,n,ix,o,M=s.ray_cast(dep,p+Vector((0,0,2.1)),Vector((0,0,-1)),distance=4.2);assert hit and o.name==f'2004 {region} corridor corridor refined upper promenade paving' and abs(l.z-p.z)<.06;c.location=l+Vector((0,0,1.65));d=Vector(V[min(i+4,len(V)-1),15]-V[max(i-4,0),15]);d.z=0;d.normalize();w=Vector(V[i,-1]-V[i,15]);w.z=0;w.normalize();d0=(d if heading=='north' else -d if heading=='south' else .48*d+w*(1 if heading=='west' else -1));d0.z=-.055;c.rotation_euler=d0.to_track_quat('-Z','Y').to_euler();s.render.filepath=str(R/f'original-corridor-{region}-{time}-{mode}-{heading}-{i}-{suffix}-private.png');bpy.ops.render.render(write_still=True);checks.append(dict(row=i,eyeHeightM=1.65,heading=heading))
 audit['walkingViews']=checks
(R/f'original-corridor-{region}-{time}-{mode}-audit-private.json').write_text(json.dumps(audit,indent=2))
