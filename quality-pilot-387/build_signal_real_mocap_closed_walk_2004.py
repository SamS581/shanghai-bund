"""One real closed mocap-driven HSRD-100 visitor on audited land.
Digital Reality Lab HSRD-100 and Ian Mason 100STYLE Dataset, CC BY 4.0.
Photographic body texture, captured leg motion, root-only contact correction.
No autonomous pathfinding or invented source identity. Captured endpoint closure corrected and verified."""
from pathlib import Path
import bpy,numpy as np,json
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967/cc0-animated-visitors'
def build():
 D=np.load(R/'scan-leg-mocap-loop-corrected.npz');V=D['vertices'].copy();P=json.load(open(R/'mocap-closed-walk-lane-plan.json'));assert P['candidateCount']>0
 plan=P['selected'][0];G=np.array(plan['ground']);right=np.asarray(plan['right']);forward=np.asarray(plan['forward']);start=np.asarray(plan['startXY']);assert len(G)==len(V)==282
 src=R/'HSR0015-Body-015_LOD2.obj';vertices=[];uv=[];faces=[];fuv=[]
 for row in src.open():
  if row.startswith('v '):vertices.append(list(map(float,row.split()[1:4])))
  elif row.startswith('vt '):uv.append(list(map(float,row.split()[1:3])))
  elif row.startswith('f '):
   f=[v.split('/')for v in row.split()[1:]];assert len(f)==3;faces.append([int(x[0])-1 for x in f]);fuv.append([int(x[1])-1 for x in f])
 assert np.allclose(np.array(vertices),D['base']) and np.array_equal(faces,D['faces'])
 X=V.copy();X[:,:,:2]=V[:,:,0,None]*right+V[:,:,1,None]*forward+start
 X[:,:,2]=V[:,:,2]+G[:,2,None]+.004
 s=bpy.context.scene;bpy.context.view_layer.update();deps=bpy.context.evaluated_depsgraph_get()
 # Check actual contact-support locations, not only the path centroid. Probe
 # each shoe's lowest vertices separately to avoid adjusting for raised toes.
 support=[];footMask=(D['base'][:,2]<.085);xc=np.median(D['base'][(D['base'][:,2]>.77)&(D['base'][:,2]<.92),0])
 def ground(p):
  loc=Vector((p[0],p[1],p[2]+2))
  for _ in range(25):
   ok,l,n,ix,o,ma=s.ray_cast(deps,loc,Vector((0,0,-1)),distance=5)
   if not ok:return None
   if n.z>.65 and any(k in o.name.lower()for k in ('upper path','upper promenade','upper deck','promenade paving')):return np.array(l)
   loc=l+Vector((0,0,-.02))
  return None
 for i in range(len(V)):
  offsets=[];minHeight=[]
  for side in (-1,1):
   idx=np.flatnonzero(footMask&((D['base'][:,0]-xc)*side>0));q=X[i,idx];q=q[np.argsort(q[:,2])[:8]]
   for p in q:
    g=ground(p);assert g is not None,('no shoe support',i,side);offsets.append(float(g[2]-p[2]))
   minHeight.append(float(q[:,2].min()-G[i,2]))
  correction=max(0.,max(offsets)+.002);assert correction<.08,('ground correction outlier',i,correction)
  X[i,:,2]+=correction;support.append({'frame':i,'verticalCorrectionM':correction,'minimumAfterM':-max(offsets)+correction})
 name='2004 captured neutral closed walk anonymous visitor pilot'
 mesh=bpy.data.meshes.new(name);mesh.from_pydata(X[0],[],faces);mesh.update();o=bpy.data.objects.new(name,mesh);s.collection.objects.link(o);u=mesh.uv_layers.new(name='actual scan UV')
 for f in mesh.polygons:
  f.use_smooth=True
  for li,j in zip(f.loop_indices,fuv[f.index]):u.data[li].uv=uv[j]
 mat=bpy.data.materials.new('Digital Reality Lab HSRD-100 walking clothing diffuse');mat.use_nodes=True;nt=mat.node_tree;p=nt.nodes.get('Principled BSDF');im=bpy.data.images.load(str(R/'HSR0015-Body-015_LOD2_u0_v0_diffuse.png'),check_existing=True);im.pack();tex=nt.nodes.new('ShaderNodeTexImage');tex.image=im;nt.links.new(tex.outputs['Color'],p.inputs['Base Color']);p.inputs['Roughness'].default_value=.58;mesh.materials.append(mat)
 basis=o.shape_key_add(name='Basis');keys=mesh.shape_keys;keys.use_relative=False
 for i in range(1,len(X)):
  k=o.shape_key_add(name=f'Captured pose {i:02d}',from_mix=False);k.data.foreach_set('co',X[i].astype(np.float32).ravel());k.interpolation='KEY_LINEAR'
 for i,k in enumerate(keys.key_blocks):
  keys.eval_time=k.frame;keys.keyframe_insert(data_path='eval_time',frame=1+i*337/(len(X)-1))
 # Exact closed pose and loop over 337 frames; linear source sampling.
 if keys.animation_data and keys.animation_data.action:
  for fc in keys.animation_data.action.fcurves:
   for kp in fc.keyframe_points:kp.interpolation='LINEAR'
   fc.modifiers.new(type='CYCLES')
 o['source']='Digital Reality Lab HSRD-100 HSR0015 Body-015 CC BY 4.0; 100STYLE Dataset Ian Mason CC BY 4.0';o['motion']='closed captured 14.04s diagnostic; hands retained scan pose'
 s.render.fps=24;s.frame_start=1;s.frame_end=338
 assert np.abs(X[-1]-X[0]).max()<.0001,('grounded scene seam',float(np.abs(X[-1]-X[0]).max()))
 result=dict(poses=len(X),vertices=len(X[0]),supportProbes=16*len(X),maxGroundCorrectionM=max(v['verticalCorrectionM']for v in support),minSoleClearanceM=min(v['minimumAfterM']for v in support),lanePlan={k:v for k,v in plan.items()if k not in ('rootXY','ground','startXY','forward','right')})
 (R/'mocap-closed-walk-scene-audit-private.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True);return o,X,plan
