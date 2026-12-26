"""Validated geometry consistency across day/night/dusk physical modes.
Actual full-context comparisons; no source imagery is fetched or published here."""
import bpy,json,time,numpy as np
from pathlib import Path
from mathutils import Vector,Matrix
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';A=J/'signal-tower-daylight-candidate-1709';O=J/'signal-shared-geometry-1719';O.mkdir(exist_ok=True);s=bpy.context.scene;cam=s.camera
obj=bpy.data.objects['1651 Signal Tower source-constrained'];old=obj.data;orig=np.load(A/'geometry-recovery-private/gutzlaff-signal-mesh.npz');new=np.load(A/'signal-east-annex-corrected-v1-private.npz');v=new['vertices'];f=new['triangles'];mid=new['material_ids'].copy();prefix,suffix=11656,39753
if len(old.polygons)==len(f):
 actual_v=np.array([p.co[:] for p in old.vertices])
 assert np.max(np.abs(actual_v-v[:,[0,2,1]]*[1,-1,1]))<1e-4
 mesh=old
else:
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
import sys
mode=sys.argv[sys.argv.index('--')+1] if '--' in sys.argv else 'night';assert mode in ('night','day','dusk')
obj.data=mesh
# Append exact measured six lamp/pier meshes only if not already present.
source=J/'signal-lantern-quality-1716/signal-unified-night-lantern-230W-quality-1716.blend';made=[]
if mode!='night' and not any(o.name.startswith('1712 measured')for o in s.objects):
 with bpy.data.libraries.load(str(source),link=False)as (df,dt):dt.objects=[n for n in df.objects if n.startswith('1712 measured')]
 for o in dt.objects:
  if o is not None:s.collection.objects.link(o);made.append(o.name)
for o in s.objects:
 if o.type=='MESH' and o.name.startswith('1712 measured'):
  for m in o.data.materials:
   if 'opal tapered shade' in m.name and m.use_nodes:
    b=next(n for n in m.node_tree.nodes if n.type=='BSDF_PRINCIPLED')
    if mode!='night':b.inputs['Emission Strength'].default_value=.25 if mode=='dusk' else 0.
# The optional planting is selected only by caller after upper/translated and lower diagnostic render gate.
plant_selected='--plant' in sys.argv;plant_added=[]
if plant_selected and not any(o.name.startswith('1718 ')for o in s.objects):
 src=J/'signal-planting-terrace-render-1718/signal-dusk-planting-terrace-candidate-1718.blend'
 with bpy.data.libraries.load(str(src),link=False)as (df,dt):dt.objects=[n for n in df.objects if n.startswith('1718 ')]
 for o in dt.objects:
  if o is not None:s.collection.objects.link(o);plant_added.append(o.name)
# The six physical lamp/pier objects have the same positions in every mode. Retain night only local light objects; no extra unvalidated dusk light.
report={'mode':mode,'limits':'Selected annex geometry only: preserve existing mode-specific materials. Append exact previously validated measured lamp/pier mesh, alternate day no emission / dusk small approximate shade glow; no new route. No new lights in day/dusk.','appendedObjects':made,'plantSelectedByCaller':plant_selected,'appendedPlantObjects':plant_added,'towerTriangles':len(obj.data.polygons),'physicalFixtureObjects':[o.name for o in s.objects if o.name.startswith('1712 measured')],'actualViews':[]}
(O/f'{mode}-shared-geometry-public.json').write_text(json.dumps(report,indent=2));bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/f'signal-shared-{mode}-1719.blend'))
s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=False;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_denoising=False;s.cycles.samples=24;s.cycles.adaptive_threshold=.11;s.render.use_persistent_data=False;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.clip_end=5000;s.render.resolution_percentage=100;s.render.use_border=False;s.render.use_crop_to_border=False;cam.data.shift_x=cam.data.shift_y=0
def w(v):return Vector((float(v[0]),-float(v[2]),float(v[1])))
def look(C,T,W,H,lens):
 cam.location=w(C);cam.rotation_euler=(w(T)-cam.location).to_track_quat('-Z','Y').to_euler();cam.data.lens=lens;cam.data.shift_x=cam.data.shift_y=0;s.render.resolution_x=W;s.render.resolution_y=H
def render(label):
 s.render.filepath=str(O/(mode+'-'+label+'.png'));t=time.time();bpy.ops.render.render(write_still=True);report['actualViews'].append({'label':label,'seconds':time.time()-t,'resolution':[s.render.resolution_x,s.render.resolution_y]});(O/f'{mode}-shared-geometry-public.json').write_text(json.dumps(report,indent=2))
rows=json.load(open(J/'signal-lantern-render-1712/lantern-render-public.json'))['cameras'];q=rows[0];look(q['xyz'],q['target'],900,600,24);render('nearA');cfg=json.load(open(J/'signal-river-landmarks-actual-1666/river-landmarks-public.json'));look(cfg['actualWalkingHeightCameraXYZ'],[153,7,500],900,600,35);render('tower-walk')

if plant_selected:
 q=rows[0];look(q['xyz'],[176.1,-1.,495.],900,600,25);render('planting-upper-walk')
