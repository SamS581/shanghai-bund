"""Integrated middle-shore actual physical preview, selected local layers only.
Static source-released HSRD-100 adult scans on prior fictional aggregate
source-density placements. No browser, animation, global day/night or realism claim.
"""
import bpy,numpy as np,json,os,sys,runpy
from pathlib import Path
from mathutils import Vector
root=Path.cwd()/'quality-pilot-387';R=root/'journey-expansion-1493/signal-near-rail-1967';s=bpy.context.scene;c=s.camera;assert 'integrated-static-cache' in bpy.data.filepath
args=sys.argv[sys.argv.index('--')+1:];assert len(args)==2;views=[a.split(':')for a in args];audit={}
for ob in s.objects:
 if ob.name.startswith('2004 sixth scenic far skyline supported ribbons'):ob.hide_render=True
# Only previously qualified optional layers, no rejected sky/ribbon/second bow.
for label,name in [('facades','middle_tower_faces'),('pair','middle_left_pair_solid')]:
 audit[label]=runpy.run_path(str(root/f'build_signal_original_corridor_{name}_2004.py'))['build']()
audit['fixtureCleanup']=runpy.run_path(str(root/'build_signal_original_corridor_middle_scoped_rail_fixture_2004.py'))['build'](True,False)
for label,name in [('firstBow','middle_rail_bay_correction'),('singleBand','middle_rail_bay_paving_band'),('continuousBands','middle_paving_continuous_bands'),('crossSeamBow','middle_continuous_rail_geometry')]:
 audit[label]=runpy.run_path(str(root/f'build_signal_original_corridor_{name}_2004.py'))['build']()
# Run source-only opaque silhouette gate on exact assets before physical candidate.
runpy.run_path(str(root/'audit_signal_original_corridor_middle_source_leaf_substitution_bvh_2004.py'));import gc;gc.collect()
Q=json.loads((R/'original-corridor-middle-source-leaf-substitution-bvh-audit-private.json').read_text());assert Q['qualified'],'Source silhouette nonregression gate failed; do not render candidate'
audit['sourceLeafReplacement']=runpy.run_path(str(root/'build_signal_original_corridor_middle_source_leaf_substitution_2004.py'))['build']()
os.environ['BUND_SCAN_EXTENDED']='1';os.environ['BUND_SCAN_FULL_ROUTE']='1';audit['crowd']=runpy.run_path(str(root/'build_signal_original_corridor_middle_integrated_scanned_visitors_2004.py'))['build'](267,80,True)
assert audit['crowd']['placed']>40 and audit['crowd']['centerForwardSamples']==audit['crowd']['centerForwardClear'] and audit['crowd']['footResidualMaxM']<1.e-5
s.render.resolution_x=768;s.render.resolution_y=512;s.render.resolution_percentage=100;s.render.use_border=s.render.use_crop_to_border=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.shift_x=c.data.shift_y=0;c.data.lens=27;s.cycles.samples=24;s.cycles.adaptive_threshold=.09;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=False;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_persistent_data=False
funcs=runpy.run_path(str(root/'cull_signal_original_corridor_camera_region_2004.py'));checks=[];positions=[]
for reg,index,heading in views:
 i=int(index);assert reg in ('third','fourth');bpy.context.view_layer.update();D=json.loads((R/f'original-corridor-{reg}-refined-deck-private.json').read_text());V=np.asarray(D['vertices']).reshape(-1,31,3);assert 1<=i<len(V)-1;p=Vector(V[i,15]);dep=bpy.context.evaluated_depsgraph_get();hit,ground,n,ix,o,M=s.ray_cast(dep,p+Vector((0,0,2.1)),Vector((0,0,-1)),distance=4.2);assert hit and o.name==f'2004 {reg} corridor corridor refined upper promenade paving' and abs(ground.z-p.z)<.06;c.location=ground+Vector((0,0,1.65));t=Vector(V[min(i+4,len(V)-1),15]-V[max(i-4,0),15]);t.z=0;t.normalize();out=Vector(V[i,0]-V[i,15]);out.z=0;out.normalize()
 h={'along':t+out*.27,'river':out,'heritage':-out}[heading];h.z=-.10;h.normalize();c.rotation_euler=h.to_track_quat('-Z','Y').to_euler()
 assert not s.ray_cast(dep,c.location,t,distance=1.5)[0] and not s.ray_cast(dep,c.location,-t,distance=1.5)[0];positions.append(np.array(c.location));hidden,scope=funcs['cull'](c);s.render.filepath=str(R/f'original-corridor-middle-integrated-source-leaf-{reg}-{i}-{heading}-actual-private.png');print('integrated actual',reg,i,heading,flush=True);bpy.ops.render.render(write_still=True);funcs['restore'](hidden);checks.append(dict(region=reg,row=i,heading=heading,eyeHeightM=1.65,groundRayDeviationM=float(abs(ground.z-p.z)),forwardBackwardCenterClear=True,renderScope=scope))
(R/'original-corridor-middle-integrated-source-leaf-audit-private.json').write_text(json.dumps(dict(layers=audit,views=checks,translatedDistanceM=[float(np.linalg.norm(a-b))for a,b in zip(positions[:-1],positions[1:])],limits='Actual raw physical integrated middle-shore dusk source-leaf candidate, licensed anonymous static scans, not animation or source identifications, no day/night/browser validation.'),indent=2))
