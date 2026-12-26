"""Independent dusk geometry-only signal tower test.
Actual full-context comparisons; no source imagery is fetched or published here."""
import bpy,json,time,numpy as np
from pathlib import Path
from mathutils import Vector,Matrix
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';A=J/'signal-tower-daylight-candidate-1709';O=J/'signal-tower-geometry-dusk-1713';O.mkdir(exist_ok=True);s=bpy.context.scene;cam=s.camera
obj=bpy.data.objects['1651 Signal Tower source-constrained'];old=obj.data;orig=np.load(A/'geometry-recovery-private/gutzlaff-signal-mesh.npz');new=np.load(A/'signal-east-annex-corrected-v1-private.npz');v=new['vertices'];f=new['triangles'];mid=new['material_ids'].copy();prefix,suffix=11656,39753
assert len(old.polygons)==len(orig['triangles'])
actual_v=np.array([p.co[:] for p in old.vertices])
orig_v=orig['vertices'][:,[0,2,1]]*[1,-1,1]
assert np.max(np.abs(actual_v-orig_v))<1e-4, float(np.max(np.abs(actual_v-orig_v)))
old_m=np.array([p.material_index for p in old.polygons]);mid[:prefix]=old_m[:prefix];mid[-suffix:]=old_m[-suffix:]
# Preserve any prior material overrides also for byte-identical triangles inside the changed region.
def key(v0,f0):return tuple(np.round(v0[f0].reshape(-1),5))
matches={key(orig['vertices'],orig['triangles'][i]):old_m[i] for i in range(prefix,len(old_m)-suffix)}
for i in range(prefix,len(mid)-suffix):mid[i]=matches.get(key(v,f[i]),mid[i])
mesh=bpy.data.meshes.new('1710 conservatively recentered east bays');mesh.from_pydata([(float(x),-float(z),float(y))for x,y,z in v],[],f.tolist());mesh.update()
for m in old.materials:mesh.materials.append(m)
for p,k in zip(mesh.polygons,mid):p.material_index=int(k)
# Retain exact existing physical dusk materials. Fixed crop on independent reserve views.
s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=False;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_denoising=False;s.cycles.samples=20;s.cycles.adaptive_threshold=.12;s.render.use_persistent_data=False
cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.clip_end=5000;s.render.resolution_percentage=100;s.render.use_border=True;s.render.use_crop_to_border=True;cam.data.lens=36*410/800;cam.data.shift_x=cam.data.shift_y=0;s.render.resolution_x=800;s.render.resolution_y=650
def w(v):return Vector((float(v[0]),-float(v[2]),float(v[1])))
ids=['1145270468501751','1112185375156197','2248926842645933','1778329123243485'];rows={r['id']:r for r in json.load(open(A/'geometry-recovery-private/journey-registered-poses-1505-private.json'))};obs=json.load(open(A/'2026-upper-annex-reserve-observations-private.json'));rep={'limits':'Same actual camera, only geometry replacement. Fixed crop encloses upper/lower annex, surrounding scene unchanged; no fit to withheld imagery. Existing dusk materials preserved with exact index override on unchanged triangles.','actualViews':[]}
for i,k in enumerate(ids):
 row=rows[k];assert row['role']=='appearance-reserve';C=row['candidateCameraLocalM'];cam.location=w(C);cam.rotation_euler=(w([153,16,500])-cam.location).to_track_quat('-Z','Y').to_euler();xy=np.array(list(obs[i].values()));x0=max(0,int(xy[:,0].min()-58));x1=min(800,int(xy[:,0].max()+58));y0=max(0,int(xy[:,1].min()-45));y1=min(650,int(xy[:,1].max()+60));s.render.border_min_x=x0/800;s.render.border_max_x=x1/800;s.render.border_min_y=(650-y1)/650;s.render.border_max_y=(650-y0)/650
 for tag,m in [('old',old),('candidate',mesh)]:
  obj.data=m;label=f'reserve{i}-{tag}';s.render.filepath=str(O/(label+'.png'));t=time.time();bpy.ops.render.render(write_still=True);rep['actualViews'].append({'label':label,'cropXYXY':[x0,y0,x1,y1],'seconds':time.time()-t});(O/'dusk-geometry-render-public.json').write_text(json.dumps(rep,indent=2))
obj.data=mesh;s.render.use_border=False;s.render.use_crop_to_border=False;bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-dusk-geometry-candidate-1713.blend'))
