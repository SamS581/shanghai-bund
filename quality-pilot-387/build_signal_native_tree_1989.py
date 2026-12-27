"""Trial natural CC0 tree geometry in the observed adjacent roadside hull.
Two grounded representative instances, not source-measured species. Existing
only explicitly superseded added crown layers are hidden for fair comparison.
"""
import bpy,numpy as np,json,time,math
from pathlib import Path
from mathutils import Vector,Matrix
O=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';H=np.load(O/'adjacent-roadside-crown-hull-private.npz');p=H['points'];Q=np.load(O/'local-canopy-calibrated-private.npz');C,A,K=Q['C'],Q['frame'],Q['K'];s=bpy.context.scene;cam=s.camera;deps=bpy.context.evaluated_depsgraph_get()
def w(a):return Vector((a[0],-a[2],a[1]))
# Test actual modeled land, not road, before selecting. No source-specific
# tree species assertion. Source constrained crown hue/geometry approximate.
roots=[];zs=[574.7,581.0]
audit=json.load(open(O/'adjacent-tree-root-audit-private.json'))
land=[x for x in audit if 'lower stone and city land' in x.get('material','')]
for j,z in enumerate(zs):
 candidates=sorted(land,key=lambda a:np.linalg.norm(np.array(a['mapXZ'])-[210.5,z]))
 supported=False
 for a in candidates:
  x,z0=a['mapXZ']
  if any(np.linalg.norm(np.array([x,z0])-np.array(v)[[0,2]])<2.3 for v in roots):continue
  good=True;heights=[]
  for dx,dz in [(0,0),(.20,0),(-.20,0),(0,.20),(0,-.20)]:
   hit,l,n,ix,o,ma=s.ray_cast(deps,w([x+dx,a['groundM']+3,z0+dz]),Vector((0,0,-1)),distance=8)
   if not hit or n.z<.7:good=False;break
   ob=o.evaluated_get(deps);m=ob.data.materials[ob.data.polygons[ix].material_index].name
   if 'lower stone and city land' not in m:good=False;break
   heights.append(float(l.z))
  if good:
   roots.append([x,heights[0]-.015,z0]);supported=True;break
 assert supported,'no non-road support'
print('ROOTS SUPPORTED',len(roots),flush=True)
old=[o for o in s.objects if o.type=='MESH' and not o.hide_render and (o.name.startswith('1984 adjacent new hull')or o.name.startswith('1984 adjacent new source bounded')or o.name.startswith('1984 fill new hull')or o.name.startswith('1984 fill new source bounded')or o.name.startswith('1984 adjacent inferred planted trunk'))]
assert len(old)>=3, [o.name for o in old]
before=set(bpy.data.objects);path=Path.cwd()/'quality-pilot-387/cc0-tree-assets-1988/jacaranda-1k/jacaranda_compact_1989.gltf'
bpy.ops.import_scene.gltf(filepath=str(path));new=[o for o in bpy.data.objects if o not in before and o.type=='MESH'];assert len(new)==1
ob=new[0];ob.name='1989 natural representative roadside tree A';ob.data.calc_loop_triangles();mesh=ob.data
# Base narrowing only on lower 3m, preserving all main trunk and leaf shapes above.
v=np.empty(len(mesh.vertices)*3,dtype=np.float32);mesh.vertices.foreach_get('co',v);v=v.reshape(-1,3);M=np.array(ob.matrix_world);a=v@M[:3,:3].T+M[:3,3];assert np.abs(M-np.eye(4)).max()<1e-5
base=float(a[:,2].min());h=np.maximum(a[:,2]-base,0);factor=.50+.50*np.clip(h/3,0,1);a[:,:2]*=factor[:,None];mesh.vertices.foreach_set('co',a.astype(np.float32).ravel());mesh.update()
# Material adapted to the actually dark green local canopy, no baked emissions.
for m in mesh.materials:
 if 'leaves' not in m.name:continue
 nodes=m.node_tree.nodes;links=m.node_tree.links;bs=next(n for n in nodes if n.type=='BSDF_PRINCIPLED')
 oldcol=bs.inputs['Base Color'].links[0].from_socket;mul=nodes.new('ShaderNodeMixRGB');mul.blend_type='MULTIPLY';mul.inputs[0].default_value=1.;mul.inputs[2].default_value=(.55,.76,.46,1);links.new(oldcol,mul.inputs[1]);links.new(mul.outputs[0],bs.inputs['Base Color'])
 # Light transmittance should be physical; leaf alpha remains source asset.
# Two tree instances share one mesh, differing scale, lean and heading.
q=np.median(p[:,2]);target=[p[p[:,2]<q],p[p[:,2]>=q]]
for j,root in enumerate(roots):
 if j:
  o=ob.copy();o.data=mesh;o.name='1989 natural representative roadside tree B';s.collection.objects.link(o);new.append(o)
 else:o=ob
 pts=target[j];med=np.median(pts,axis=0);spread=np.percentile(pts,95,axis=0)-np.percentile(pts,5,axis=0)
 sx=float(np.clip(spread[0]/18.2,.28,.45));sy=float(np.clip(spread[2]/13.7,.4,.70));sz=float(np.clip((med[1]-root[1])/12.3,.70,.88))
 # source x-offset is approximate leaning crown, base exactly rooted.
 lx=float((med[0]-root[0])/12.3);ly=float((-med[2]+root[2])/12.3)
 sign=(-1 if j else 1);T=Matrix(((sx*sign,0,lx,root[0]-lx*base),(0,sy*sign,ly,-root[2]-ly*base),(0,0,sz,root[1]-sz*base),(0,0,0,1)));o.matrix_world=T
for o in old:o.hide_render=True
bpy.context.view_layer.update();bpy.context.preferences.filepaths.save_version=0;bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-dusk-native-tree-1989-trial.blend'))
# Compare the identical original camera crop; no held-out view used for fitting.
s.cycles.samples=24;s.cycles.adaptive_threshold=.12;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='512';s.render.use_persistent_data=False;s.render.resolution_x=1800;s.render.resolution_y=1200;s.render.resolution_percentage=50;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.shift_x=cam.data.shift_y=0;cam.data.lens=36*K[0,0]/1800;frame=np.array([w(v)for v in A]);cam.rotation_euler=Matrix(np.column_stack([frame[0],-frame[1],-frame[2]])).to_euler()
views=[]
for i in [64,66]:
 cam.location=w(C[i]);co=(p-C[i])@A.T;uv=(co[:,:2]/co[:,2,None]*K[0,0]+K[:2,2])*.5;x,y=np.maximum(np.floor(uv.min(0)-18).astype(int),0);X,Y=np.minimum(np.ceil(uv.max(0)+18).astype(int),[900,600]);s.render.use_border=s.render.use_crop_to_border=True;s.render.border_min_x=x/900;s.render.border_max_x=X/900;s.render.border_min_y=1-Y/600;s.render.border_max_y=1-y/600
 for on in [False,True]:
  for o in new:o.hide_render=not on
  for o in old:o.hide_render=on
  bpy.context.view_layer.update();s.render.filepath=str(O/f'native-tree-reserve{i}-{"candidate" if on else "prior"}-private.png');t=time.time();bpy.ops.render.render(write_still=True)
  views.append({'wholePhotoReserve':i,'crop':list(map(int,[x,y,X,Y])),'variant':'candidate'if on else'prior','seconds':time.time()-t})
(O/'native-tree-1989-render-public.json').write_text(json.dumps({'source':'https://polyhaven.com/a/jacaranda_tree','license':'CC0','limits':'Representative source-bounded crown, not measured species or individual leaves; two model-ground-supported inferred roots. Existing separately added crown layers hidden only in candidate.','retainedSharedTriangles':len(mesh.loop_triangles),'instanceCount':len(new),'hiddenPriorObjectCount':len(old),'views':views},indent=2))
