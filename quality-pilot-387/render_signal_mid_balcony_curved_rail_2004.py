"""Actual calibrated cropped physical scene, camera and crop frozen prior to
candidate. Separate source training and reserve rows; no photograph compositing."""
import bpy,numpy as np,json,sys
from pathlib import Path
from mathutils import Matrix,Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';R=J/'signal-near-rail-1967';i=int(sys.argv[-2]);tag=sys.argv[-1]
C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];q={int(x['row']):x for x in json.loads((R/'mid-balcony-angled-stair-source-camera-private.json').read_text())}[i];A=np.asarray(q['cameraFrame']);B=np.array([[1,0,0],[0,0,-1],[0,1,0]])
s=bpy.context.scene;cam=s.camera;cam.location=Vector(B@C[i]);cam.rotation_euler=Matrix(B@A.T@np.diag([1,-1,-1])).to_euler()
cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.lens=36*q['focalPx']/1200;cam.data.shift_x=cam.data.shift_y=0
s.cycles.samples=24;s.cycles.adaptive_threshold=.10;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True
s.render.use_simplify=True;s.cycles.texture_limit_render='512';s.cycles.use_persistent_data=False;s.render.resolution_x=800;s.render.resolution_y=600;s.render.resolution_percentage=100
s.render.use_border=True;s.render.use_crop_to_border=True
box={59:(180,770,250,560),60:(0,570,250,580),61:(100,650,300,510),62:(100,550,270,480),63:(120,365,245,385),57:(350,570,200,325),64:(130,310,230,355),66:(100,245,240,350)}[i]
x0,x1,y0,y1=box;s.render.border_min_x=x0/800;s.render.border_max_x=x1/800;s.render.border_min_y=1-y1/600;s.render.border_max_y=1-y0/600
if i==60 and tag=='prior':
 import collections
 ob=bpy.data.objects['1651 retaining edges and inferred non-notch guard'];m=ob.data
 fit=json.loads((R/'mid-balcony-curved-rail-fit-private.json').read_text())
 X=np.asarray([tuple(ob.matrix_world@v.co)for v in m.vertices]);P=np.array([[r['point'][0],-r['point'][2],r['point'][1]]for r in fit.values()])
 lo=P.min(0)-[3,3,2];hi=P.max(0)+[3,3,2]
 parent=list(range(len(X)))
 def find(x):
  while parent[x]!=x:parent[x]=parent[parent[x]];x=parent[x]
  return x
 for e in m.edges:
  a,b=(find(j)for j in e.vertices)
  if a!=b:parent[max(a,b)]=min(a,b)
 faces=collections.defaultdict(list);verts=collections.defaultdict(set)
 for p in m.polygons:
  k=find(p.vertices[0]);faces[k].append(p.index);verts[k].update(p.vertices)
 rows=[]
 for k,v in verts.items():
  zz=X[sorted(v)];lb,ub=zz.min(0),zz.max(0)
  if np.any(ub<lo)or np.any(lb>hi):continue
  rows.append({'root':int(k),'boundsMin':lb.tolist(),'boundsMax':ub.tolist(),'faces':faces[k],'materials':dict(collections.Counter(m.materials[m.polygons[j].material_index].name for j in faces[k]))})
 (R/'mid-balcony-guard-components-private.json').write_text(json.dumps(rows,indent=2));print('local guard connected components',len(rows),[(r['root'],len(r['faces']),r['materials'])for r in rows],flush=True)
 # Evaluate actual deck receiver edge around source-estimated missing lamp/plinth.
 qlamp=json.loads((R/'mid-balcony-right-lamp-fit-private.json').read_text());lc=np.array([qlamp['top'][0],-qlamp['top'][2],qlamp['top'][1]]);deps=bpy.context.evaluated_depsgraph_get();grid=[]
 for dy in (-2.,-1.,0.,1.,2.):
  for dx in np.arange(-4.,2.51,.25):
   loc=Vector((lc[0]+dx,lc[1]+dy,4.0));hit,l,n,ix,o,ma=s.ray_cast(deps,loc,Vector((0,0,-1)),distance=20)
   if hit:grid.append({'dx':float(dx),'dy':dy,'object':o.name,'z':float(l.z),'normalZ':float(n.z)})
 (R/'mid-balcony-lamp-deck-edge-grid-private.json').write_text(json.dumps(grid,indent=2))
if tag=='front-guard':
 import runpy
 mod=runpy.run_path(str(Path.cwd()/'quality-pilot-387/build_signal_mid_balcony_curved_rail_2004.py'));report=mod['build']();print(json.dumps(report),flush=True);(R/'mid-balcony-curved-rail-build-trial-public.json').write_text(json.dumps(report,indent=2))
if tag=='rear-panel':
 import runpy
 mod=runpy.run_path(str(Path.cwd()/'quality-pilot-387/build_signal_mid_balcony_curved_rail_panel_2004.py'));report=mod['build_panel']();print(json.dumps(report),flush=True);(R/'mid-balcony-rear-panel-trial-public.json').write_text(json.dumps(report,indent=2))
if tag=='edge':
 import runpy
 mod=runpy.run_path(str(Path.cwd()/'quality-pilot-387/build_signal_mid_balcony_curved_edge_2004.py'));report=mod['build_edge']();print(json.dumps(report),flush=True);(R/'mid-balcony-curved-edge-trial-public.json').write_text(json.dumps(report,indent=2))
if tag=='continuous':
 import runpy
 m=runpy.run_path(str(Path.cwd()/'quality-pilot-387/build_signal_mid_balcony_continuous_edge_2004.py'));report=m['build_edge']();print(json.dumps(report),flush=True);(R/'mid-balcony-continuous-edge-trial-public.json').write_text(json.dumps(report,indent=2))
s.render.filepath=str(R/f'mid-balcony-rail-{q["part"]}{i}-{tag}-private.png');bpy.ops.render.render(write_still=True)

