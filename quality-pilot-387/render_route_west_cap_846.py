"""Test only the single generic solid passing route-wide source sky audit.
Two frozen holdouts near maximum training contradictions, centered on the
old geometry's roof. No source image read by renderer; one paired camera."""
import bpy,json,math,time,numpy as np
from pathlib import Path
from mathutils import Matrix,Vector
p=Path.cwd()/'quality-pilot-387';d=p/'west-route-cap-846-actual';d.mkdir(exist_ok=True)
sour=(p/'render_route_radiance_527.py').read_text();exec(compile(sour.split('\nargs=sys.argv')[0],'route_quality_shared','exec'));exec(compile((p/'smooth_route_sky_nodes_766.py').read_text(),'sky766','exec'))
a=json.load(open(p/'west-route-audit-836/route-height-837-public.json'))['stagedGenericSolids'];assert len(a)==1;q=a[0];o=bpy.data.objects[q['name']];mat=o.matrix_world.copy();inv=mat.inverted();V=np.array([mat@v.co for v in o.data.vertices]);lo=V.min(0);hi=V.max(0);center=(lo+hi)/2;target=np.array([center[0],hi[2]-4,-center[1]])
hold=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='holdout'];cases=[]
for z in [-125,-105]:
 q0=min(hold,key=lambda u:abs(u['cameraLocalM'][2]-z));C=np.array(q0['cameraLocalM']);fw=target-C;fw/=np.linalg.norm(fw);rr=np.cross(fw,[0,1,0]);rr/=np.linalg.norm(rr);dd=np.cross(fw,rr);R=np.stack([rr,dd,fw]);fov=50.
 cases.append({'sourceId':q0['id'],'C':C.tolist(),'R':R.tolist(),'fov':fov,'key':f'roof-{z}'})
assert len({c['sourceId'] for c in cases})==2
(d/'cases-private.json').write_text(json.dumps(cases,indent=2))
s.render.use_persistent_data=False;s.cycles.use_denoising=False;s.cycles.samples=18;s.cycles.adaptive_threshold=.05;s.render.resolution_x=s.render.resolution_y=512;s.render.resolution_percentage=100
exec(compile((p/'actual_render_passes_417.py').read_text(),'actual_auxiliary','exec'));outs=add_passes()
report=[]
for kind in ['base','cap']:
 if kind=='cap':
  old=float(hi[2]);base=float(lo[2]);cap=q['candidateCap'];assert base+8<cap<old
  for v in o.data.vertices:
   pos=mat@v.co;pos.z=base+(pos.z-base)*(cap-base)/(old-base);v.co=inv@pos
  o.data.update()
 for c in cases:
  mode_setup('dusk');apply_optional_mode('dusk',enable_near=True,enable_day_ground=True)
  C=Vector(c['C']);R=Matrix(c['R']);cam=s.camera;cam.location=M@C;cam.rotation_euler=(M@R.transposed()@Matrix(((1,0,0),(0,-1,0),(0,0,-1)))).to_euler();cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36;cam.data.lens=36/(2*math.tan(math.radians(c['fov'])/2));cam.data.shift_x=cam.data.shift_y=0;cam.data.clip_end=5000
  set_route_sky_766(C.z,'dusk',True);bpy.context.view_layer.update();pass_path(outs,d/(c['key']+'-'+kind));s.render.filepath=str(d/(c['key']+'-'+kind+'.png'));t=time.time();bpy.ops.render.render(write_still=True)
  report.append({'key':c['key'],'variant':kind,'actual':True,'seconds':time.time()-t});(d/'report-public.json').write_text(json.dumps(report,indent=2))
