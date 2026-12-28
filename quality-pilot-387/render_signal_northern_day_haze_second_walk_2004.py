"""Actual walking view on a saved corrected visible deck. Verify measured
walking eye height from selected rendered stone geometry."""
import bpy,numpy as np,json,sys,runpy
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';mode,tag=sys.argv[-2:];s=bpy.context.scene;c=s.camera;C=np.load(R.parent/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];W=lambda q: Vector((q[0],-q[2],q[1]));s.frame_set(85);print(json.dumps(runpy.run_path(str(Path.cwd()/'quality-pilot-387/build_signal_northern_alternate_light_mesh_2004.py'))['build'](mode,True)),flush=True) if tag=='day-haze-52-candidate' else None;D=json.load(open(R/'visible-deck-eye-feet-audit-private.json'));rows=[q for q in D['eyes'] if q['offset']==0 and q['proposedClear']]
assert rows; candidates=sorted(rows,key=lambda q:abs(q['row']-74));p=candidates[0];i=p['row'];deps=bpy.context.evaluated_depsgraph_get();loc=W(C[i])+Vector((0,0,2.));g=None
for _ in range(60):
 ok,l,n,idx,o,m=s.ray_cast(deps,loc,Vector((0,0,-1)),distance=15)
 if not ok:break
 if n.z>.55 and o.name=='1792 connected graded photographic-pattern stone deck':g=l;break
 loc=l+Vector((0,0,-.015))
assert g is not None
c.location=g+Vector((0,0,1.65))
q=next(v for v in json.load(open(R/'northern-west-extended-camera-private.json')) if v['row']==i);direction=W(np.array(q['cameraFrame'])[2]);direction.z=-.035;c.rotation_euler=direction.to_track_quat('-Z','Y').to_euler();c.data.lens=25
s.render.resolution_x=640;s.render.resolution_y=480;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.shift_x=c.data.shift_y=0;s.render.resolution_percentage=100;s.render.use_border=s.render.use_crop_to_border=False
s.cycles.samples=48 if mode=='night' else 24;s.cycles.adaptive_threshold=.09;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True
s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_persistent_data=False
print('row',i,'prior deck height',p['visible'],'new deck height',g.z,'actual chosen physical height',c.location.z-g.z,flush=True)
s.render.filepath=str(R/f'selected-deck-proxy-walk-{mode}-{tag}-actual-private.png');bpy.ops.render.render(write_still=True)
