"""Render actual walking views from a locally cached, already assembled
static dusk scene. No scene rebuild or previous selected file overwrite.
Optional fixed regional anonymous CC0 population, exact ground and eye checks."""
import bpy,numpy as np,json,sys,os,runpy
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';root=Path.cwd()/'quality-pilot-387';s=bpy.context.scene;c=s.camera
args=sys.argv[sys.argv.index('--')+1:];assert args;center=float(args[0]);frames=[q.split(':')for q in args[1:]]
scanned=os.environ.get('BUND_SCAN_CROWD')=='1';assert 'integrated-static-cache' in bpy.data.filepath;state=runpy.run_path(str(root/'build_signal_original_corridor_remaining_cc0_crowd_2004.py'))['build'](center,float(os.environ.get('BUND_CROWD_WIDTH','65')),scanned)
print('cached crowd audit',state,flush=True)
wardrobe=os.environ.get('BUND_WARDROBE')=='1';assert not (wardrobe and scanned);wardrobeAudit=runpy.run_path(str(root/'build_signal_original_corridor_anonymous_wardrobe_2004.py'))['build']() if wardrobe else {};print('wardrobe audit',wardrobeAudit,flush=True)
variant=os.environ.get('BUND_VENDOR_DETAIL')=='1';vendor=runpy.run_path(str(root/'build_signal_original_corridor_vendor_display_2004.py'))['build']() if variant else {};print('vendor audit',vendor,flush=True)
skyScope=os.environ.get('BUND_REGION_LOCAL_SKY')=='1';skyFuncs=runpy.run_path(str(root/'build_signal_original_corridor_regional_sky_scope_2004.py')) if skyScope else {};skyOriginal=skyFuncs['snapshot']() if skyScope else {}
forward=os.environ.get('BUND_FORWARD_PROXY','none');assert forward in ('none','cleanup','canopy','complete','complete-canopy');forwardAudit={}
if forward in ('cleanup','canopy'):forwardAudit['cleanup']=runpy.run_path(str(root/'build_signal_original_corridor_forward_proxy_cleanup_2004.py'))['build']()
if forward in ('complete','complete-canopy'):forwardAudit['completeCleanup']=runpy.run_path(str(root/'build_signal_original_corridor_forward_proxy_cleanup_complete_2004.py'))['build']()
if forward in ('canopy','complete-canopy'):forwardAudit['canopy']=runpy.run_path(str(root/'build_signal_original_corridor_future_canopy_hull_2004.py'))['build']()
endpoint=os.environ.get('BUND_ENDPOINT_CONTEXT')=='1'
if endpoint:forwardAudit['endpointContext']=runpy.run_path(str(root/'build_signal_original_corridor_endpoint_context_2004.py'))['build']()
endpointCrowd=os.environ.get('BUND_ENDPOINT_CROWD')=='1'
if endpointCrowd:assert endpoint;forwardAudit['endpointCrowd']=runpy.run_path(str(root/'build_signal_original_corridor_endpoint_crowd_2004.py'))['build']()
forwardSkyline=os.environ.get('BUND_FORWARD_SKYLINE')=='1'
if forwardSkyline:forwardAudit['forwardSkyline']=runpy.run_path(str(root/'build_signal_original_corridor_sixth_forward_skyline_anchor_2004.py'))['build'](0.)
pudongSkyline=os.environ.get('BUND_PUDONG_SKYLINE')=='1'
if pudongSkyline:forwardAudit['pudongSkyline']=runpy.run_path(str(root/'build_signal_original_corridor_sixth_pudong_skyline_selected_2004.py'))['build']()
skyCleanup=os.environ.get('BUND_FORWARD_SKY_CLEANUP')=='1';canopyLeaves=os.environ.get('BUND_CANOPY_LEAVES')=='1';hedgeBand=os.environ.get('BUND_HEDGE_BAND')=='1'
if skyCleanup:forwardAudit['skyCleanup']=runpy.run_path(str(root/'build_signal_original_corridor_forward_sky_conflict_cleanup_2004.py'))['build']()
towerRect=os.environ.get('BUND_TOWER_RECTANGULAR')=='1'
if towerRect:assert forwardSkyline;forwardAudit['rectangularTowerFront']=runpy.run_path(str(root/'build_signal_original_corridor_sixth_tower_faces_2004.py'))['build'](('rectangular_front',))
if canopyLeaves:assert forward in ('canopy','complete-canopy');forwardAudit['canopyLeaves']=runpy.run_path(str(root/'build_signal_original_corridor_sixth_canopy_leaf_surface_2004.py'))['build']()
if hedgeBand:forwardAudit['hedgeBand']=runpy.run_path(str(root/'build_signal_original_corridor_sixth_hedge_band_2004.py'))['build']()
pierPBR=os.environ.get('BUND_PIER_PBR')=='1'
if pierPBR:forwardAudit['pierPBR']=runpy.run_path(str(root/'build_signal_original_corridor_pier_pbr_2004.py'))['build']()
firstGrid=os.environ.get('BUND_FIRST_PUDONG')=='1'
if firstGrid:assert skyScope;forwardAudit['firstPudongGrid']=runpy.run_path(str(root/'build_signal_original_corridor_first_pudong_skyline_anchor_2004.py'))['build'](0.)
## Experimental visual-quality candidate; do not enable by default.
middleGrid=os.environ.get('BUND_MIDDLE_PUDONG')=='1'
middleStationRange=()
if middleGrid:
 assert skyScope
 middleFuncs=runpy.run_path(str(root/'build_signal_original_corridor_middle_pudong_skyline_anchor_2004.py'))
 forwardAudit['middlePudongGrid']=middleFuncs['build'](0.)
 middleStationRange=middleFuncs['source_station_range']()
 forwardAudit['middlePudongGrid']['sourcePathIntervalM']=middleStationRange
skyCurrent=skyFuncs['snapshot']() if skyScope else {}
analyticSky=os.environ.get('BUND_ANALYTIC_SKY')=='1';localWater=os.environ.get('BUND_LOCAL_WATER')=='1';oldWorld=s.world
if analyticSky:forwardAudit['analyticDuskSky']=runpy.run_path(str(root/'build_signal_original_corridor_dusk_analytic_sky_2004.py'))['build']();analyticWorld=s.world
if localWater:
 m=bpy.data.materials['2004 original corridor nonperiodic dusk river trial'];waterOut=next(n for n in m.node_tree.nodes if n.type=='OUTPUT_MATERIAL'and n.is_active_output);originalWaterSocket=waterOut.inputs['Surface'].links[0].from_socket;forwardAudit['firstWaterScope']=runpy.run_path(str(root/'build_signal_original_corridor_first_water_scope_2004.py'))['build']();physicalWaterSocket=waterOut.inputs['Surface'].links[0].from_socket
print('forward proxy audit',forwardAudit,flush=True)
s.render.resolution_x=768;s.render.resolution_y=512;s.render.resolution_percentage=100;s.render.use_border=s.render.use_crop_to_border=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.shift_x=c.data.shift_y=0;c.data.lens=24.;s.cycles.samples=24;s.cycles.adaptive_threshold=.09;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=os.environ.get('BUND_NO_LIGHT_TREE')!='1';s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_persistent_data=False
quality=os.environ.get('BUND_QUALITY')=='1'
if quality:
 s.cycles.samples=64;s.cycles.adaptive_threshold=.045;s.cycles.texture_limit_render='2048';s.cycles.use_denoising=False
preview=os.environ.get('BUND_PREVIEW')=='1';suffix=('preview' if preview else 'actual')+('-display' if variant else '')+('-forward-'+forward if forward!='none' else '')+('-endpoint' if endpoint else '')+('-wardrobe' if wardrobe else '')+('-forward-skyline' if forwardSkyline else '')+('-pudong-skyline' if pudongSkyline else '')+('-sky-cleanup' if skyCleanup else '')+('-canopy-leaves' if canopyLeaves else '')+('-hedge-band' if hedgeBand else '')+('-endpoint-crowd' if endpointCrowd else '')+('-tower-rectangular' if towerRect else '')+('-scan-crowd' if scanned else '')+('-extended-poses' if scanned and os.environ.get('BUND_SCAN_EXTENDED')=='1' else '')+('-pier-pbr' if pierPBR else '')+('-full-route' if scanned and os.environ.get('BUND_SCAN_FULL_ROUTE')=='1' else '')+('-regional-sky' if skyScope else '')+('-first-pudong' if firstGrid else '')+('-middle-pudong' if middleGrid else '')+('-quality64-raw' if quality else '')+('-analytic-sky' if analyticSky else '')+('-local-water' if localWater else '')
# The scene population band is part of the render identity. Preserve earlier
# default-band artifacts while distinguishing alternate crowd centers/widths.
width=float(os.environ.get('BUND_CROWD_WIDTH','65'))
if center!=472 or width!=55:suffix+=f'-center{center:g}-width{width:g}'
# Preserve full variant settings; cap the artifact path component length.
import hashlib
fullSuffix=suffix;flags={k:v for k,v in sorted(os.environ.items()) if k.startswith('BUND_')}
if len(suffix)>178:suffix=suffix[:65].rstrip('-')+'-cfg-'+hashlib.sha256(json.dumps(dict(arguments=args,flags=flags),sort_keys=True).encode()).hexdigest()[:16]+'-'+('preview' if preview else 'actual')
renderConfiguration=dict(arguments=args,flags=flags,fullVariant=fullSuffix,artifactVariant=suffix)
assert not (preview and quality)
if preview:s.render.resolution_percentage=50;s.cycles.samples=12
dep=bpy.context.evaluated_depsgraph_get();checks=[]
for reg,row,heading in frames:
 if analyticSky:s.world=analyticWorld if reg=='first' else oldWorld
 if localWater:m.node_tree.links.new(physicalWaterSocket if reg=='first' else originalWaterSocket,waterOut.inputs['Surface'])
 bpy.context.view_layer.update()
 assert reg in ('first','second','third','fourth','fifth','sixth') and heading in ('north','south','east','west');i=int(row);D=json.load(open(R/('original-corridor-refined-deck-private.json' if reg=='first' else 'original-corridor-next-refined-deck-private.json' if reg=='second' else f'original-corridor-{reg}-refined-deck-private.json')));V=np.asarray(D['vertices']).reshape(-1,31,3);assert 0<=i<len(V);p=Vector(V[i,15]);station=float(D['stationStart']+(D['stationEnd']-D['stationStart'])*i/(len(V)-1))
 mid=bool(middleGrid and reg in ('third','fourth') and middleStationRange[0]<=station<=middleStationRange[1]);skyAudit=skyFuncs['apply'](skyOriginal,skyCurrent,reg=='sixth',reg=='first' and firstGrid,mid) if skyScope else {}
 if skyScope:dep=bpy.context.evaluated_depsgraph_get()
 hit,l,n,ix,o,M=s.ray_cast(dep,p+Vector((0,0,2.1)),Vector((0,0,-1)),distance=4.2);expected=('2004 original corridor refined upper promenade paving' if reg=='first' else '2004 next corridor corridor refined upper promenade paving' if reg=='second' else f'2004 {reg} corridor corridor refined upper promenade paving');assert hit and o.name==expected and abs(l.z-p.z)<.06
 c.location=l+Vector((0,0,1.65));d=Vector(V[min(i+4,len(V)-1),15]-V[max(i-4,0),15]);d.z=0;d.normalize();w=Vector(V[i,-1]-V[i,15]);w.z=0;w.normalize();d0=(d if heading=='north' else -d if heading=='south' else .48*d+w*(1 if heading=='west' else -1));d0.z=-.055;c.rotation_euler=d0.to_track_quat('-Z','Y').to_euler()
 # A pedestrian can naturally enter the view, but the centerline is
 # explicitly kept clear in both walking directions.
 hit=s.ray_cast(dep,c.location,d,distance=1.5);assert not hit[0]
 scope={}
 if os.environ.get('BUND_REGION_CULL')=='1':
  funcs=runpy.run_path(str(root/'cull_signal_original_corridor_camera_region_2004.py'));hidden,scope=funcs['cull'](c);print('render region scope',scope,flush=True)
 s.render.filepath=str(R/f'original-corridor-{reg}-dusk-cached-tour-{heading}-{i}-{suffix}-private.png');print('cached actual eye height',reg,i,heading,flush=True)
 (R/f'original-corridor-dusk-cached-crowd-{center:.0f}-{suffix}-pre-render-audit-private.json').write_text(json.dumps(dict(crowd=state,regionScope=scope,renderConfiguration=renderConfiguration),indent=2))
 bpy.ops.render.render(write_still=True);checks.append(dict(region=reg,row=i,heading=heading,eyeHeightM=1.65,centerForwardClear=True,regionScope=scope,regionalSkyline=skyAudit))
 if scope:funcs['restore'](hidden)
(R/f'original-corridor-dusk-cached-crowd-{center:.0f}-{suffix}-audit-private.json').write_text(json.dumps(dict(crowd=state,walkingViews=checks,vendorDisplay=vendor,forwardProxy=forwardAudit,wardrobe=wardrobeAudit,renderConfiguration=renderConfiguration),indent=2))
