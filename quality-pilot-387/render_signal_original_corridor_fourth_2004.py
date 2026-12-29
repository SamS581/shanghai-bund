"""Actual fourth regional physical scene candidate and baseline in the same
source-camera frame or true walking eye height. Previous global scenes are
not edited; dusk original source only, alternate lighting is approximation."""
import bpy,numpy as np,json,sys,runpy,os
from pathlib import Path
from mathutils import Vector,Matrix
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';root=Path.cwd()/'quality-pilot-387';s=bpy.context.scene;c=s.camera;s.frame_set(85);args=sys.argv[sys.argv.index('--')+1:];time=args[0];mode=args[1];assert time in ('day','dusk','night') and mode in ('baseline','fourth','walk','walk-crowd')
def build(stem,*arg):return runpy.run_path(str(root/f'build_signal_original_corridor_{stem}_2004.py'))['build'](*arg)
audit={}
for stem in ('refined_deck','landward','proxy_cleanup','next_refined_deck','next_proxy_cleanup','third_refined_deck'):build(stem)
if time=='dusk':audit['duskAppearance']=build('dusk_sky_water',True,3);audit['magnolia']=build('third_magnolia_surface')
for stem in ('third_landward','third_wall','third_shrub','third_shrub_volumes','third_shrub_seating'):audit[stem]=build(stem)
audit['thirdTree']=build('third_asset_trees',True,1.15);audit['thirdHull']=build('third_canopy_hull');audit['thirdSourceCanopy']=build('third_canopy_textured',True,True)
audit['futureTrees']=runpy.run_path(str(root/'build_signal_original_corridor_future_canopy_2004.py'))['build']()
if 'hull' in args:audit['futureHull']=runpy.run_path(str(root/'build_signal_original_corridor_future_canopy_hull_2004.py'))['build']()
if mode!='baseline':
 audit['fourth']=build('fourth_refined_deck')
 if 'native' in args:audit['nativeTiles']=runpy.run_path(str(root/'build_signal_original_corridor_native_deck_tiles_2004.py'))['build']('fourth')
 if 'cleanup' in args:audit['fourthCleanup']=build('fourth_proxy_cleanup')
 audit['clearance']=runpy.run_path(str(root/'audit_signal_original_corridor_fourth_integrated_2004.py'))['audit_static']()
if mode=='walk-crowd':
 audit['thirdCrowd']=build('third_visitors',True,True)
 audit['futureCrowd']=runpy.run_path(str(root/'build_signal_original_corridor_future_anonymous_visitors_2004.py'))['build']()
 if 'vendor' in args:audit['vendor']=build('third_vendor',time!='day')
if time!='dusk':
 for m in bpy.data.materials:
  if m.use_nodes and any(k in m.name for k in ('third canopy projected tile','inferred matte dense shrub','future porous physically shaded foliage')):
   for n in m.node_tree.nodes:
    if n.type=='BSDF_PRINCIPLED':n.inputs['Emission Strength'].default_value=0.
s.render.resolution_x=900;s.render.resolution_y=450;s.render.resolution_percentage=100;s.render.use_border=s.render.use_crop_to_border=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.shift_x=c.data.shift_y=0;s.cycles.samples=24;s.cycles.adaptive_threshold=.09;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_persistent_data=False
preview=os.environ.get('BUND_PREVIEW')=='1';suffix=('native-' if 'native' in args else '')+('preview' if preview else 'actual')
if preview:s.render.resolution_percentage=50;s.cycles.samples=12
if mode in ('baseline','fourth'):
 B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);C={q['row']:q for q in json.load(open(R/'original-corridor-fourth-reserve-cameras-private.json'))}
 rows=[int(q)for q in args[2:]if q.isdigit()] or [92,107]
 for i in rows:
  q=C[i];assert q['part']=='holdout';M=np.asarray(q['cameraFrame']);c.location=Vector(B@np.asarray(q['cameraLocalM']));c.rotation_euler=Matrix(B@M.T@np.diag([1,-1,-1])).to_euler();c.data.lens=36*q['focalPx']/900;s.render.filepath=str(R/f'original-corridor-fourth-{time}-{mode}-{i}-{suffix}-private.png');bpy.ops.render.render(write_still=True)
else:
 D=json.load(open(R/'original-corridor-fourth-refined-deck-private.json'));V=np.asarray(D['vertices']).reshape(-1,31,3);s.render.resolution_x=768;s.render.resolution_y=512;c.data.lens=24.;rows=[int(q)for q in args[2:]if q.isdigit()] or [70,140];heading=next((x for x in ('east','west','north','south')if x in args),'north');bpy.context.view_layer.update();dep=bpy.context.evaluated_depsgraph_get();checks=[]
 for i in rows:
  p=Vector(V[i,15]);hit,l,n,ix,o,M=s.ray_cast(dep,p+Vector((0,0,2.1)),Vector((0,0,-1)),distance=4.2);assert hit and o.name=='2004 fourth corridor corridor refined upper promenade paving' and abs(l.z-p.z)<.06;c.location=l+Vector((0,0,1.65));d=Vector(V[min(i+4,len(V)-1),15]-V[max(i-4,0),15]);d.z=0;d.normalize();w=Vector(V[i,-1]-V[i,15]);w.z=0;w.normalize();d0=(d if heading=='north' else -d if heading=='south' else .48*d+w*(1 if heading=='west' else -1));d0.z=-.055;c.rotation_euler=d0.to_track_quat('-Z','Y').to_euler();s.render.filepath=str(R/f'original-corridor-fourth-{time}-{mode}-{heading}-{i}-{suffix}-private.png');bpy.ops.render.render(write_still=True);checks.append(dict(row=i,eyeHeightM=1.65,heading=heading))
 audit['walkingViews']=checks
(R/f'original-corridor-fourth-{time}-{mode}-audit-private.json').write_text(json.dumps(audit,indent=2))
